//! Injectable HTTP transport plus SSE / NDJSON decoders.
//!
//! All provider and vector-store clients send requests through [`HttpTransport`]. Production
//! code uses [`ReqwestTransport`]; tests use [`MockTransport`], which serves scripted responses
//! and records every request so wire formats can be asserted without network access.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use serde_json::Value;

use crate::error::{NexuraError, Result};

/// HTTP method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
    Put,
    Patch,
    Delete,
    Head,
}

impl Method {
    pub fn as_str(&self) -> &'static str {
        match self {
            Method::Get => "GET",
            Method::Post => "POST",
            Method::Put => "PUT",
            Method::Patch => "PATCH",
            Method::Delete => "DELETE",
            Method::Head => "HEAD",
        }
    }
}

/// An outgoing request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: Method,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Bytes>,
    pub timeout: Option<Duration>,
}

impl HttpRequest {
    pub fn new(method: Method, url: impl Into<String>) -> Self {
        Self { method, url: url.into(), headers: Vec::new(), body: None, timeout: None }
    }

    pub fn get(url: impl Into<String>) -> Self {
        Self::new(Method::Get, url)
    }

    pub fn post(url: impl Into<String>) -> Self {
        Self::new(Method::Post, url)
    }

    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }

    pub fn bearer(self, token: &str) -> Self {
        self.header("authorization", format!("Bearer {token}"))
    }

    pub fn json(mut self, body: &Value) -> Self {
        self.body = Some(Bytes::from(serde_json::to_vec(body).expect("json serializes")));
        self.headers.push(("content-type".into(), "application/json".into()));
        self
    }

    pub fn body(mut self, b: impl Into<Bytes>) -> Self {
        self.body = Some(b.into());
        self
    }

    pub fn timeout(mut self, t: Option<Duration>) -> Self {
        self.timeout = t;
        self
    }

    /// Request body parsed as JSON (test helper).
    pub fn json_body(&self) -> Option<Value> {
        self.body.as_ref().and_then(|b| serde_json::from_slice(b).ok())
    }

    pub fn header_value(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// Streaming response body.
pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>;

/// A response with a streaming body.
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: ByteStream,
}

impl std::fmt::Debug for HttpResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpResponse").field("status", &self.status).field("headers", &self.headers).finish()
    }
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// Collect the whole body.
    pub async fn bytes(self) -> Result<Bytes> {
        let mut body = self.body;
        let mut buf = Vec::new();
        while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk?);
        }
        Ok(Bytes::from(buf))
    }

    pub async fn text(self) -> Result<String> {
        let b = self.bytes().await?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    pub async fn json(self) -> Result<Value> {
        let b = self.bytes().await?;
        if b.is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_slice(&b).map_err(|e| NexuraError::Serialization(format!("invalid JSON response: {e}")))
    }

    /// Retry-After header in seconds (integer form).
    pub fn retry_after(&self) -> Option<Duration> {
        self.header("retry-after").and_then(|v| v.trim().parse::<f64>().ok()).map(Duration::from_secs_f64)
    }
}

/// The transport abstraction.
#[async_trait]
pub trait HttpTransport: Send + Sync {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse>;
}

/// Shared transport handle.
pub type DynTransport = Arc<dyn HttpTransport>;

/// Production transport on `reqwest` (rustls). Redirects are not followed and proxy env vars
/// are ignored by default, so credentials never leak to unexpected hosts.
#[derive(Clone)]
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl Default for ReqwestTransport {
    fn default() -> Self {
        Self::new(Duration::from_secs(600))
    }
}

impl ReqwestTransport {
    pub fn new(default_timeout: Duration) -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(default_timeout)
            .build()
            .expect("reqwest client builds");
        Self { client }
    }

    pub fn from_client(client: reqwest::Client) -> Self {
        Self { client }
    }

    /// Shared default instance.
    pub fn shared() -> DynTransport {
        static T: once_cell_lite::Lazy = once_cell_lite::Lazy::new();
        T.get()
    }
}

mod once_cell_lite {
    use super::*;
    use std::sync::OnceLock;
    pub struct Lazy(OnceLock<DynTransport>);
    impl Lazy {
        pub const fn new() -> Self {
            Self(OnceLock::new())
        }
        pub fn get(&self) -> DynTransport {
            self.0.get_or_init(|| Arc::new(ReqwestTransport::default())).clone()
        }
    }
}

#[async_trait]
impl HttpTransport for ReqwestTransport {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse> {
        let method = reqwest::Method::from_bytes(req.method.as_str().as_bytes())
            .map_err(|e| NexuraError::Http(e.to_string()))?;
        let mut rb = self.client.request(method, &req.url);
        for (k, v) in &req.headers {
            rb = rb.header(k, v);
        }
        if let Some(b) = req.body {
            rb = rb.body(b);
        }
        if let Some(t) = req.timeout {
            rb = rb.timeout(t);
        }
        let resp = rb.send().await?;
        let status = resp.status().as_u16();
        let headers = resp
            .headers()
            .iter()
            .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
            .collect();
        let body = resp.bytes_stream().map(|r| r.map_err(NexuraError::from));
        Ok(HttpResponse { status, headers, body: Box::pin(body) })
    }
}

/// A scripted response for [`MockTransport`].
#[derive(Debug, Clone)]
pub struct MockResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    /// Body chunks (each yielded separately to exercise streaming parsers).
    pub chunks: Vec<Bytes>,
}

impl MockResponse {
    pub fn json(status: u16, v: Value) -> Self {
        Self {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            chunks: vec![Bytes::from(serde_json::to_vec(&v).expect("json"))],
        }
    }

    pub fn text(status: u16, s: impl Into<String>) -> Self {
        Self { status, headers: vec![], chunks: vec![Bytes::from(s.into())] }
    }

    /// An SSE body from `(event, data)` pairs; `event` None omits the `event:` line.
    pub fn sse(events: &[(Option<&str>, &str)]) -> Self {
        let chunks = events
            .iter()
            .map(|(ev, data)| {
                let mut s = String::new();
                if let Some(e) = ev {
                    s.push_str("event: ");
                    s.push_str(e);
                    s.push('\n');
                }
                for line in data.split('\n') {
                    s.push_str("data: ");
                    s.push_str(line);
                    s.push('\n');
                }
                s.push('\n');
                Bytes::from(s)
            })
            .collect();
        Self { status: 200, headers: vec![("content-type".into(), "text/event-stream".into())], chunks }
    }

    /// NDJSON body, one chunk per line.
    pub fn ndjson(lines: &[Value]) -> Self {
        Self {
            status: 200,
            headers: vec![("content-type".into(), "application/x-ndjson".into())],
            chunks: lines.iter().map(|l| Bytes::from(format!("{l}\n"))).collect(),
        }
    }

    pub fn with_header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

type Matcher = Box<dyn Fn(&HttpRequest) -> bool + Send + Sync>;

/// Scripted transport for tests: routes are matched in order (first match wins and is consumed
/// unless registered as `always`); otherwise the FIFO queue is used. Every request is recorded.
#[derive(Default, Clone)]
pub struct MockTransport {
    inner: Arc<Mutex<MockInner>>,
}

#[derive(Default)]
struct MockInner {
    queue: VecDeque<MockResponse>,
    routes: Vec<(Matcher, MockResponse, bool)>,
    requests: Vec<HttpRequest>,
}

impl MockTransport {
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue a response (served FIFO when no route matches).
    pub fn push(&self, r: MockResponse) -> &Self {
        self.inner.lock().queue.push_back(r);
        self
    }

    /// Serve `r` once for requests whose `METHOD url` contains `pattern`.
    pub fn route(&self, method: Method, url_contains: &str, r: MockResponse) -> &Self {
        let pat = url_contains.to_string();
        self.inner.lock().routes.push((Box::new(move |q: &HttpRequest| q.method == method && q.url.contains(&pat)), r, false));
        self
    }

    /// Serve `r` for every matching request.
    pub fn route_always(&self, method: Method, url_contains: &str, r: MockResponse) -> &Self {
        let pat = url_contains.to_string();
        self.inner.lock().routes.push((Box::new(move |q: &HttpRequest| q.method == method && q.url.contains(&pat)), r, true));
        self
    }

    pub fn requests(&self) -> Vec<HttpRequest> {
        self.inner.lock().requests.clone()
    }

    pub fn last_request(&self) -> Option<HttpRequest> {
        self.inner.lock().requests.last().cloned()
    }

    pub fn arc(self) -> DynTransport {
        Arc::new(self)
    }
}

#[async_trait]
impl HttpTransport for MockTransport {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse> {
        let resp = {
            let mut g = self.inner.lock();
            g.requests.push(req.clone());
            let found = g.routes.iter().position(|(matches, _, _)| matches(&req));
            match found {
                Some(i) if g.routes[i].2 => g.routes[i].1.clone(),
                Some(i) => g.routes.remove(i).1,
                None => g.queue.pop_front().ok_or_else(|| {
                    NexuraError::Http(format!("MockTransport: no response scripted for {} {}", req.method.as_str(), req.url))
                })?,
            }
        };
        let chunks: Vec<Result<Bytes>> = resp.chunks.into_iter().map(Ok).collect();
        Ok(HttpResponse { status: resp.status, headers: resp.headers, body: Box::pin(futures::stream::iter(chunks)) })
    }
}

/// One Server-Sent Event.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

/// Incremental SSE decoder (WHATWG rules: `data:` lines joined by `\n`, blank line dispatches,
/// `:` comments ignored, CRLF tolerated).
#[derive(Debug, Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    cur: SseEvent,
    has_data: bool,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line).into_owned();
            self.process_line(&line, &mut out);
        }
        out
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            if self.has_data || self.cur.event.is_some() {
                out.push(std::mem::take(&mut self.cur));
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

    /// Flush a trailing event without a final blank line.
    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.buf.is_empty() {
            let rest = String::from_utf8_lossy(&std::mem::take(&mut self.buf)).into_owned();
            let mut out = Vec::new();
            self.process_line(rest.trim_end_matches('\r'), &mut out);
        }
        if self.has_data {
            self.has_data = false;
            Some(std::mem::take(&mut self.cur))
        } else {
            None
        }
    }
}

/// Turn a byte stream into SSE events.
pub fn sse_stream(body: ByteStream) -> Pin<Box<dyn Stream<Item = Result<SseEvent>> + Send>> {
    Box::pin(async_stream::try_stream! {
        let mut dec = SseDecoder::new();
        let mut body = body;
        while let Some(chunk) = body.next().await {
            let chunk = chunk?;
            for ev in dec.feed(&chunk) {
                yield ev;
            }
        }
        if let Some(ev) = dec.finish() {
            yield ev;
        }
    })
}

/// Turn a byte stream of newline-delimited JSON into values (blank lines skipped).
pub fn ndjson_stream(body: ByteStream) -> Pin<Box<dyn Stream<Item = Result<Value>> + Send>> {
    Box::pin(async_stream::try_stream! {
        let mut buf: Vec<u8> = Vec::new();
        let mut body = body;
        while let Some(chunk) = body.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let s = String::from_utf8_lossy(&line);
                let s = s.trim();
                if !s.is_empty() {
                    let v: Value = serde_json::from_str(s)?;
                    yield v;
                }
            }
        }
        let s = String::from_utf8_lossy(&buf);
        let s = s.trim();
        if !s.is_empty() {
            let v: Value = serde_json::from_str(s)?;
            yield v;
        }
    })
}

/// Truncate and redact an error body before it goes into an error message.
///
/// Secrets are replaced in the full body *before* truncating, so a secret that straddles the
/// 500-character cut can never leak a prefix.
pub fn safe_error_snippet(body: &str, secrets: &[&str]) -> String {
    let mut s = body.to_string();
    for sec in secrets {
        if !sec.is_empty() {
            s = s.replace(sec, "[redacted]");
        }
    }
    s.chars().take(500).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_split_across_chunks() {
        let mut d = SseDecoder::new();
        let mut evs = d.feed(b"event: a\ndata: {\"x\"");
        assert!(evs.is_empty());
        evs.extend(d.feed(b":1}\r\n\r\n: comment\ndata: l1\ndata: l2\n\n"));
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].event.as_deref(), Some("a"));
        assert_eq!(evs[0].data, "{\"x\":1}");
        assert_eq!(evs[1].data, "l1\nl2");
    }

    #[test]
    fn snippet_redacts_before_truncating() {
        let secret = "sk-SECRETSECRETSECRET";
        let body = format!("{}{}", "x".repeat(490), secret);
        let s = safe_error_snippet(&body, &[secret]);
        assert!(!s.contains("sk-SECR"), "secret prefix leaked: {s}");
        assert!(s.ends_with("[redacted]"));
    }

    #[test]
    fn sse_trailing_event_flushed() {
        let mut d = SseDecoder::new();
        assert!(d.feed(b"data: [DONE]").is_empty());
        assert_eq!(d.finish().unwrap().data, "[DONE]");
    }

    #[tokio::test]
    async fn mock_routes_and_records() {
        let m = MockTransport::new();
        m.route(Method::Post, "/chat", MockResponse::json(200, serde_json::json!({"ok": true})));
        m.push(MockResponse::text(404, "nope"));
        let r = m.send(HttpRequest::post("http://x/chat").json(&serde_json::json!({"a":1}))).await.unwrap();
        assert_eq!(r.json().await.unwrap()["ok"], true);
        let r2 = m.send(HttpRequest::get("http://x/other")).await.unwrap();
        assert_eq!(r2.status, 404);
        assert_eq!(m.requests().len(), 2);
        assert_eq!(m.requests()[0].json_body().unwrap()["a"], 1);
    }

    #[tokio::test]
    async fn ndjson_parses_lines() {
        let m = MockTransport::new();
        m.push(MockResponse::ndjson(&[serde_json::json!({"a":1}), serde_json::json!({"a":2})]));
        let r = m.send(HttpRequest::get("http://x")).await.unwrap();
        let vals: Vec<Value> = ndjson_stream(r.body).map(|v| v.unwrap()).collect().await;
        assert_eq!(vals.len(), 2);
    }

    #[tokio::test]
    async fn sse_stream_over_mock() {
        let m = MockTransport::new();
        m.push(MockResponse::sse(&[(None, "{\"a\":1}"), (Some("done"), "[DONE]")]));
        let r = m.send(HttpRequest::get("http://x")).await.unwrap();
        let evs: Vec<SseEvent> = sse_stream(r.body).map(|v| v.unwrap()).collect().await;
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[1].event.as_deref(), Some("done"));
    }
}
