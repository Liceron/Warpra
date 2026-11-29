//! Server-sent events framing (spec 2.6) and the keep-alive JSON body of `wait` / `join`.
//!
//! The run builder streams [`SseEvent`]s through [`sse_response`]; nothing else in the crate needs
//! to know the wire format.

use std::future::Future;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;

/// One SSE event: `event: <name>`, optional `id: <seq>`, `data: <compact JSON>`.
#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    /// Event name (`metadata`, `values`, `messages/partial|node:task`, `end`, ...).
    pub event: String,
    /// Sequence number, written only for resumable runs (spec 7.11).
    pub id: Option<u64>,
    /// Payload (`null` for `end`).
    pub data: Value,
}

impl SseEvent {
    /// Event without an id.
    pub fn new(event: impl Into<String>, data: Value) -> Self {
        SseEvent { event: event.into(), id: None, data }
    }
    /// Attach the per-run sequence number.
    pub fn with_id(mut self, seq: u64) -> Self {
        self.id = Some(seq);
        self
    }
    /// The terminal `end` event (`data: null`).
    pub fn end() -> Self {
        SseEvent::new("end", Value::Null)
    }
    /// The terminal `error` event `{"error", "message"}`.
    pub fn error(error: impl Into<String>, message: impl Into<String>) -> Self {
        SseEvent::new("error", serde_json::json!({"error": error.into(), "message": message.into()}))
    }
    /// True for `end` / `error`.
    pub fn is_terminal(&self) -> bool {
        self.event == "end" || self.event == "error"
    }
    /// Encode as one SSE frame. Compact JSON never contains a raw newline, so one `data:` line suffices;
    /// newlines in the event name are replaced to keep the framing intact.
    pub fn encode(&self) -> Bytes {
        let name: String = self.event.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
        let mut s = format!("event: {name}\n");
        if let Some(id) = self.id {
            s.push_str(&format!("id: {id}\n"));
        }
        s.push_str("data: ");
        s.push_str(&serde_json::to_string(&self.data).unwrap_or_else(|_| "null".into()));
        s.push_str("\n\n");
        Bytes::from(s)
    }
}

/// The heartbeat comment frame.
pub const HEARTBEAT: &[u8] = b": heartbeat\n\n";

/// Event name for a namespaced event (spec 7.10.4): `"{event}|{seg1}|{seg2}..."`, unchanged at the root.
pub fn namespaced(event: &str, ns: &[String]) -> String {
    if ns.is_empty() {
        event.to_string()
    } else {
        format!("{event}|{}", ns.join("|"))
    }
}

/// Response headers of an SSE stream plus optional `Location` / `Content-Location` (spec 2.5).
pub fn sse_headers(location: Option<&str>, content_location: Option<&str>) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    h.insert(HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
    if let Some(l) = location.and_then(|l| HeaderValue::from_str(l).ok()) {
        h.insert(header::LOCATION, l);
    }
    if let Some(l) = content_location.and_then(|l| HeaderValue::from_str(l).ok()) {
        h.insert(header::CONTENT_LOCATION, l);
    }
    h
}

/// Frame a stream of events as an SSE body, inserting a heartbeat comment after every `heartbeat`
/// of silence. The body ends when `events` ends (callers end run streams after the terminal event).
pub fn sse_body<S>(events: S, heartbeat: Duration) -> Body
where
    S: Stream<Item = SseEvent> + Send + 'static,
{
    let framed = async_stream::stream! {
        let mut events = Box::pin(events);
        loop {
            match tokio::time::timeout(heartbeat, events.next()).await {
                Ok(Some(ev)) => yield Ok::<Bytes, std::convert::Infallible>(ev.encode()),
                Ok(None) => break,
                Err(_) => yield Ok(Bytes::from_static(HEARTBEAT)),
            }
        }
    };
    Body::from_stream(framed)
}

/// A complete 200 SSE response.
pub fn sse_response<S>(events: S, heartbeat: Duration, location: Option<&str>, content_location: Option<&str>) -> Response
where
    S: Stream<Item = SseEvent> + Send + 'static,
{
    (StatusCode::OK, sse_headers(location, content_location), sse_body(events, heartbeat)).into_response()
}

/// A 200 JSON response whose headers go out immediately; while `body` is pending a `\n` keep-alive byte
/// is sent every `keepalive` (spec 2.6 `wait` / `join`), then the compact JSON value.
pub fn keepalive_json_response<F>(body: F, keepalive: Duration, mut headers: HeaderMap) -> Response
where
    F: Future<Output = Value> + Send + 'static,
{
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let framed = async_stream::stream! {
        let mut body = Box::pin(body);
        loop {
            match tokio::time::timeout(keepalive, &mut body).await {
                Ok(v) => {
                    yield Ok::<Bytes, std::convert::Infallible>(Bytes::from(serde_json::to_vec(&v).unwrap_or_else(|_| b"null".to_vec())));
                    break;
                }
                Err(_) => yield Ok(Bytes::from_static(b"\n")),
            }
        }
    };
    (StatusCode::OK, headers, Body::from_stream(framed)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn frames() {
        assert_eq!(SseEvent::new("metadata", json!({"run_id": "r"})).encode(), Bytes::from("event: metadata\ndata: {\"run_id\":\"r\"}\n\n"));
        assert_eq!(SseEvent::end().with_id(7).encode(), Bytes::from("event: end\nid: 7\ndata: null\n\n"));
        assert!(SseEvent::error("RunCancelled", "x").is_terminal());
        assert_eq!(namespaced("values", &[]), "values");
        assert_eq!(namespaced("updates", &["a:1".into(), "b:2".into()]), "updates|a:1|b:2");
        let h = sse_headers(Some("/threads/t/runs/r/stream"), None);
        assert!(h[header::CONTENT_TYPE].to_str().unwrap().contains("text/event-stream"));
        assert_eq!(h["x-accel-buffering"], "no");
    }

    #[tokio::test(start_paused = true)]
    async fn heartbeat_during_silence() {
        let events = async_stream::stream! {
            yield SseEvent::new("metadata", json!({}));
            tokio::time::sleep(Duration::from_secs(40)).await;
            yield SseEvent::end();
        };
        let body = sse_body(events, Duration::from_secs(15));
        let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap();
        let s = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(s.starts_with("event: metadata\n"));
        assert_eq!(s.matches(": heartbeat\n\n").count(), 2);
        assert!(s.ends_with("event: end\ndata: null\n\n"));
    }

    #[tokio::test(start_paused = true)]
    async fn keepalive_body_is_valid_json() {
        let resp = keepalive_json_response(
            async {
                tokio::time::sleep(Duration::from_secs(31)).await;
                json!({"a": 1})
            },
            Duration::from_secs(15),
            HeaderMap::new(),
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&bytes[..], b"\n\n{\"a\":1}");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v, json!({"a": 1}));
    }
}
