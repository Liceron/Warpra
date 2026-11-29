//! Streamable HTTP client transport.
//!
//! Every JSON-RPC message is one `POST` with `Content-Type: application/json` and
//! `Accept: application/json, text/event-stream`; the reply is a JSON document (object or batch), an SSE
//! stream, or `202`/`204` with no body. Redirects are never followed. All traffic goes through
//! [`nexura_core::http::HttpTransport`], so tests script it with `MockTransport`.
//!
//! * 2026-07-28 requests are stateless and carry `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` and
//!   `Mcp-Param-*` headers; no session id is sent. A modern server's JSON-RPC error on HTTP 400/404 is
//!   delivered to the caller as the reply.
//! * Handshake revisions: the `Mcp-Session-Id` the server assigns is sent on every later request,
//!   `MCP-Protocol-Version` follows `initialize`, and `close` sends `DELETE`. HTTP 404 on a session is
//!   [`McpError::SessionExpired`] (the caller must reconnect).
//! * [`StreamableHttpTransport::start_listening`] opens the optional `GET` SSE stream for server notifications.
//!
//! Specs: <https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#streamable-http>,
//! <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::http::{ByteStream, DynTransport, HttpRequest, HttpResponse, Method};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::task::AbortHandle;
use tokio_util::sync::CancellationToken;

use crate::error::{McpError, McpResult};
use crate::headers::{metadata_headers, HeaderPaths, SESSION_HEADER};
use crate::jsonrpc::{codes, RequestId};
use crate::transport::{Inbound, McpTransport, TransportKind};
use crate::types::META_PROTOCOL_VERSION;

const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Connection settings. `Debug` never prints headers or the token.
#[derive(Clone)]
pub struct HttpClientConfig {
    /// MCP endpoint URL.
    pub url: String,
    /// Extra request headers (for custom auth schemes).
    pub headers: Vec<(String, String)>,
    /// Sent as `Authorization: Bearer <token>`.
    pub bearer_token: Option<String>,
    /// Per-HTTP-request timeout. For SSE responses it bounds the whole stream, so keep it above the
    /// longest tool call.
    pub request_timeout: Duration,
}

impl HttpClientConfig {
    /// Settings for `url` with a 5 minute request timeout.
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into(), headers: Vec::new(), bearer_token: None, request_timeout: Duration::from_secs(300) }
    }

    /// Authenticate with a bearer token.
    pub fn bearer(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// Add a header.
    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

impl std::fmt::Debug for HttpClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpClientConfig")
            .field("headers", &self.headers.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>())
            .field("bearer_token", &self.bearer_token.as_ref().map(|_| "[redacted]"))
            .field("request_timeout", &self.request_timeout)
            .finish()
    }
}

#[derive(Default)]
struct HttpState {
    session_id: Option<String>,
    protocol_version: Option<String>,
    tool_headers: BTreeMap<String, HeaderPaths>,
}

/// One parsed server-sent event.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SseEvent {
    /// `event:` name.
    pub event: Option<String>,
    /// Joined `data:` lines.
    pub data: String,
    /// `id:` value.
    pub id: Option<String>,
}

/// Incremental SSE parser that splits lines on CRLF, CR and LF only (as the SSE spec requires) and
/// joins multiple `data:` lines with `\n`.
#[derive(Default)]
pub struct SseParser {
    line: Vec<u8>,
    skip_lf: bool,
    cur: SseEvent,
    has_data: bool,
}

impl SseParser {
    /// Feed bytes; returns the events completed by them.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut out = Vec::new();
        for &b in chunk {
            match b {
                b'\n' if self.skip_lf => self.skip_lf = false,
                b'\r' | b'\n' => {
                    self.skip_lf = b == b'\r';
                    let line = String::from_utf8_lossy(&std::mem::take(&mut self.line)).into_owned();
                    self.process(&line, &mut out);
                }
                _ => {
                    self.skip_lf = false;
                    self.line.push(b);
                }
            }
        }
        out
    }

    /// Flush an event left open at end of stream.
    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.line.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.line)).into_owned();
            let mut sink = Vec::new();
            self.process(&line, &mut sink);
            if let Some(e) = sink.pop() {
                return Some(e);
            }
        }
        if self.has_data {
            self.has_data = false;
            return Some(std::mem::take(&mut self.cur));
        }
        None
    }

    fn process(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if self.has_data {
                out.push(std::mem::take(&mut self.cur));
            } else {
                self.cur = SseEvent::default();
            }
            self.has_data = false;
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.cur.event = Some(value.to_string()),
            "data" => {
                if self.has_data {
                    self.cur.data.push('\n');
                }
                self.cur.data.push_str(value);
                self.has_data = true;
            }
            "id" => self.cur.id = Some(value.to_string()),
            _ => {}
        }
    }
}

/// Streamable HTTP transport over an injectable [`nexura_core::http::HttpTransport`].
pub struct StreamableHttpTransport {
    http: DynTransport,
    cfg: HttpClientConfig,
    state: Mutex<HttpState>,
    tx: mpsc::UnboundedSender<Inbound>,
    rx: tokio::sync::Mutex<mpsc::UnboundedReceiver<Inbound>>,
    closed: CancellationToken,
    is_closed: AtomicBool,
    streams: Arc<Mutex<HashMap<RequestId, AbortHandle>>>,
    listen: Mutex<Option<AbortHandle>>,
}

fn modern_version(message: &Value) -> Option<String> {
    message.get("params")?.get("_meta")?.get(META_PROTOCOL_VERSION)?.as_str().map(str::to_string)
}

impl StreamableHttpTransport {
    /// New transport; nothing is sent until the first message.
    pub fn new(http: DynTransport, cfg: HttpClientConfig) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            http,
            cfg,
            state: Mutex::new(HttpState::default()),
            tx,
            rx: tokio::sync::Mutex::new(rx),
            closed: CancellationToken::new(),
            is_closed: AtomicBool::new(false),
            streams: Arc::new(Mutex::new(HashMap::new())),
            listen: Mutex::new(None),
        }
    }

    /// The `Mcp-Session-Id` currently in use.
    pub fn session_id(&self) -> Option<String> {
        self.state.lock().session_id.clone()
    }

    /// The protocol version header currently sent (handshake revisions).
    pub fn protocol_version(&self) -> Option<String> {
        self.state.lock().protocol_version.clone()
    }

    fn base_request(&self, method: Method, accept: &str) -> HttpRequest {
        let mut req = HttpRequest::new(method, self.cfg.url.clone()).timeout(Some(self.cfg.request_timeout));
        for (k, v) in &self.cfg.headers {
            req = req.header(k, v);
        }
        if let Some(t) = &self.cfg.bearer_token {
            req = req.bearer(t);
        }
        req.header("accept", accept)
    }

    fn session_headers(&self, mut req: HttpRequest) -> HttpRequest {
        let st = self.state.lock();
        if let Some(s) = &st.session_id {
            req = req.header(SESSION_HEADER, s);
        }
        if let Some(v) = &st.protocol_version {
            req = req.header("mcp-protocol-version", v);
        }
        req
    }

    fn push_value(&self, v: Value) {
        match v {
            Value::Array(items) => items.into_iter().for_each(|i| self.push_value(i)),
            other => {
                let _ = self.tx.send(Inbound::Message(other));
            }
        }
    }

    /// Open the optional `GET` stream for server-initiated notifications (handshake revisions with a
    /// session). `Ok(false)` when the server does not offer one (405 or another 4xx).
    pub async fn start_listening(&self) -> McpResult<bool> {
        if self.state.lock().session_id.is_none() {
            return Ok(false);
        }
        let req = self.session_headers(self.base_request(Method::Get, "text/event-stream"));
        let resp = self.http.send(req).await.map_err(|e| McpError::Transport(e.to_string()))?;
        if resp.status == 405 || (400..500).contains(&resp.status) {
            return Ok(false);
        }
        if !resp.is_success() {
            return Err(McpError::HttpStatus { status: resp.status });
        }
        let is_sse = resp.header("content-type").is_some_and(|c| c.contains("text/event-stream"));
        if !is_sse {
            return Ok(false);
        }
        let tx = self.tx.clone();
        let task = tokio::spawn(async move {
            pump_sse(resp.body, &tx, None).await;
        });
        *self.listen.lock() = Some(task.abort_handle());
        Ok(true)
    }
}

async fn read_capped(mut body: ByteStream, cap: usize) -> McpResult<Vec<u8>> {
    let mut buf = Vec::new();
    while let Some(chunk) = body.next().await {
        buf.extend_from_slice(&chunk.map_err(|e| McpError::Transport(e.to_string()))?);
        if buf.len() > cap {
            return Err(McpError::Transport(format!("HTTP response exceeded {cap} bytes.")));
        }
    }
    Ok(buf)
}

/// Pump SSE events from `body` into `tx`. When `request_id` is set and the stream ends without a response
/// for it, a JSON-RPC error response is synthesized so the caller does not hang.
async fn pump_sse(mut body: ByteStream, tx: &mpsc::UnboundedSender<Inbound>, request_id: Option<&RequestId>) {
    let mut parser = SseParser::default();
    let mut answered = false;
    let mut failure: Option<String> = None;
    let emit = |ev: SseEvent, answered: &mut bool| {
        if ev.data.is_empty() {
            return;
        }
        match serde_json::from_str::<Value>(&ev.data) {
            Ok(v) => {
                if let Some(id) = request_id {
                    let is_reply = |m: &Value| m.get("method").is_none() && m.get("id").and_then(RequestId::from_value).as_ref() == Some(id);
                    match &v {
                        Value::Array(items) => *answered |= items.iter().any(is_reply),
                        other => *answered |= is_reply(other),
                    }
                }
                match v {
                    Value::Array(items) => items.into_iter().for_each(|i| {
                        let _ = tx.send(Inbound::Message(i));
                    }),
                    other => {
                        let _ = tx.send(Inbound::Message(other));
                    }
                }
            }
            Err(_) => tracing::warn!("ignoring non-JSON SSE event from MCP server"),
        }
    };
    while let Some(chunk) = body.next().await {
        match chunk {
            Ok(c) => {
                for ev in parser.feed(&c) {
                    emit(ev, &mut answered);
                }
            }
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
    }
    if failure.is_none() {
        if let Some(ev) = parser.finish() {
            emit(ev, &mut answered);
        }
    }
    if let Some(id) = request_id {
        if !answered {
            let msg = failure.unwrap_or_else(|| "SSE stream ended before the response".into());
            let _ = tx.send(Inbound::Message(json!({
                "jsonrpc": "2.0", "id": id.to_value(),
                "error": {"code": codes::SERVER_ERROR, "message": format!("MCP HTTP stream failed: {msg}")}
            })));
        }
    }
}

#[async_trait]
impl McpTransport for StreamableHttpTransport {
    async fn send(&self, message: Value) -> McpResult<()> {
        if self.is_closed.load(Ordering::SeqCst) {
            return Err(McpError::Transport("Cannot send message on closed HTTP transport.".into()));
        }
        let modern = modern_version(&message);
        let mut req = self.base_request(Method::Post, "application/json, text/event-stream").header("content-type", "application/json");
        match &modern {
            Some(v) => {
                // Stateless revision: headers derive from this message's body; no session id.
                let tool_headers = self.state.lock().tool_headers.clone();
                for (k, val) in metadata_headers(&message, v, &tool_headers) {
                    req = req.header(k, val);
                }
            }
            None => req = self.session_headers(req),
        }
        req = req.body(serde_json::to_vec(&message)?);
        let request_id = message.get("id").and_then(RequestId::from_value).filter(|_| message.get("method").is_some());

        let resp: HttpResponse = self.http.send(req).await.map_err(|e| McpError::Transport(e.to_string()))?;
        let status = resp.status;
        if (300..400).contains(&status) {
            return Err(McpError::Transport(format!("MCP endpoint answered with a redirect (HTTP {status}); redirects are not followed.")));
        }
        if status == 404 && modern.is_none() && self.state.lock().session_id.is_some() {
            return Err(McpError::SessionExpired);
        }
        if status == 202 || status == 204 {
            return Ok(());
        }
        if !resp.is_success() {
            if modern.is_some() && matches!(status, 400 | 404) {
                if let (Some(id), Ok(body)) = (&request_id, read_capped(resp.body, 1 << 20).await) {
                    if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                        if v.get("error").and_then(|e| e.get("code")).and_then(Value::as_i64).is_some() {
                            // A modern server's protocol error becomes this request's reply.
                            let _ = self.tx.send(Inbound::Message(json!({"jsonrpc": "2.0", "id": id.to_value(), "error": v["error"]})));
                            return Ok(());
                        }
                    }
                }
            }
            return Err(McpError::HttpStatus { status });
        }
        if let Some(sid) = resp.header("mcp-session-id") {
            self.state.lock().session_id = Some(sid.to_string());
        }
        let is_sse = resp.header("content-type").is_some_and(|c| c.contains("text/event-stream"));
        if is_sse {
            let tx = self.tx.clone();
            let streams = self.streams.clone();
            let rid = request_id.clone();
            let done_id = request_id.clone();
            let task = tokio::spawn(async move {
                pump_sse(resp.body, &tx, rid.as_ref()).await;
                if let Some(id) = done_id {
                    streams.lock().remove(&id);
                }
            });
            if let Some(id) = request_id {
                self.streams.lock().insert(id, task.abort_handle());
            }
            return Ok(());
        }
        let bytes = read_capped(resp.body, MAX_RESPONSE_BYTES).await?;
        let body: Value = serde_json::from_slice(&bytes).map_err(|_| McpError::Transport("Failed to parse HTTP JSON-RPC response.".into()))?;
        if modern.is_none() && message.get("method").and_then(Value::as_str) == Some("initialize") {
            let items: Vec<&Value> = match &body {
                Value::Array(a) => a.iter().collect(),
                other => vec![other],
            };
            for item in items {
                if let Some(v) = item.get("result").and_then(|r| r.get("protocolVersion")).and_then(Value::as_str) {
                    self.state.lock().protocol_version = Some(v.to_string());
                }
            }
        }
        self.push_value(body);
        Ok(())
    }

    async fn recv(&self) -> McpResult<Option<Inbound>> {
        let mut rx = self.rx.lock().await;
        tokio::select! {
            _ = self.closed.cancelled() => Ok(None),
            v = rx.recv() => Ok(v),
        }
    }

    async fn close(&self) -> McpResult<()> {
        if self.is_closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.closed.cancel();
        for (_, h) in self.streams.lock().drain() {
            h.abort();
        }
        if let Some(h) = self.listen.lock().take() {
            h.abort();
        }
        if self.state.lock().session_id.is_some() {
            let req = self.session_headers(self.base_request(Method::Delete, "application/json, text/event-stream"));
            let _ = self.http.send(req).await; // 405 and failures are fine
        }
        Ok(())
    }

    fn kind(&self) -> TransportKind {
        TransportKind::Http
    }

    fn mirrors_headers(&self) -> bool {
        true
    }

    fn set_tool_headers(&self, headers: BTreeMap<String, HeaderPaths>) {
        self.state.lock().tool_headers = headers;
    }

    fn cancel_request(&self, id: &RequestId) {
        if let Some(h) = self.streams.lock().remove(id) {
            h.abort(); // dropping the response stream is the cancellation signal
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_splits_on_cr_crlf_and_lf_only() {
        let mut p = SseParser::default();
        let mut evs = p.feed(b"data: a\rdata: b\r\r");
        evs.extend(p.feed(b"event: x\r\ndata: c\r"));
        evs.extend(p.feed(b"\n\r\n: comment\n\ndata: d\n\n"));
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].data, "a\nb");
        assert_eq!((evs[1].event.as_deref(), evs[1].data.as_str()), (Some("x"), "c"));
        assert_eq!(evs[2].data, "d");
    }

    #[test]
    fn sse_parser_keeps_unicode_line_separators_inside_data() {
        let mut p = SseParser::default();
        let evs = p.feed("data: {\"s\":\"a\u{2028}b\u{85}c\"}\n\n".as_bytes());
        assert_eq!(evs.len(), 1);
        let v: Value = serde_json::from_str(&evs[0].data).unwrap();
        assert_eq!(v["s"], "a\u{2028}b\u{85}c");
    }

    #[test]
    fn sse_parser_split_chunks_and_trailing_event() {
        let mut p = SseParser::default();
        assert!(p.feed(b"id: 7\nda").is_empty());
        assert!(p.feed(b"ta: tail").is_empty());
        let e = p.finish().unwrap();
        assert_eq!((e.data.as_str(), e.id.as_deref()), ("tail", Some("7")));
        assert!(p.finish().is_none());
    }
}
