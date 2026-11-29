//! The message transport abstraction and the newline-delimited stream transport.
//!
//! [`StreamTransport`] frames JSON-RPC messages as one JSON document per line over any
//! `AsyncRead`/`AsyncWrite` pair. It backs the stdio client ([`crate::StdioTransport`]), the stdio
//! server ([`crate::McpServer::serve_stdio`]) and the in-memory pair used in tests
//! ([`duplex_pair`]). Spec: <https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#stdio>.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use crate::error::{McpError, McpResult};
use crate::headers::HeaderPaths;
use crate::jsonrpc::RequestId;

/// What a transport delivers.
#[derive(Debug, Clone, PartialEq)]
pub enum Inbound {
    /// A well-formed JSON document (object or batch array).
    Message(Value),
    /// A frame that was not valid JSON (the text is a short, lossy excerpt).
    Malformed(String),
}

/// Kind of transport; decides how the client probes for protocol era.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    /// A long-lived duplex byte stream (stdio, in-memory).
    Stream,
    /// Request/response over HTTP.
    Http,
}

/// A bidirectional JSON-RPC message channel.
#[async_trait]
pub trait McpTransport: Send + Sync + 'static {
    /// Send one JSON-RPC message (or batch).
    async fn send(&self, message: Value) -> McpResult<()>;
    /// Next incoming frame; `Ok(None)` once the peer closed.
    async fn recv(&self) -> McpResult<Option<Inbound>>;
    /// Close the transport and release its resources. Idempotent.
    async fn close(&self) -> McpResult<()>;
    /// Transport family.
    fn kind(&self) -> TransportKind {
        TransportKind::Stream
    }
    /// True when body fields are mirrored into headers (HTTP).
    fn mirrors_headers(&self) -> bool {
        false
    }
    /// Install the `x-mcp-header` maps of the listed tools (HTTP only).
    fn set_tool_headers(&self, _headers: BTreeMap<String, HeaderPaths>) {}
    /// The caller gave up on request `id`; abort any stream carrying its response.
    fn cancel_request(&self, _id: &RequestId) {}
    /// Diagnostic text (e.g. a child process's stderr tail).
    fn diagnostics(&self) -> Option<String> {
        None
    }
}

enum ReadItem {
    Frame(Inbound),
    Fatal(McpError),
}

/// Newline-delimited JSON over an async reader/writer pair.
pub struct StreamTransport {
    writer: tokio::sync::Mutex<Option<Box<dyn AsyncWrite + Send + Unpin>>>,
    rx: tokio::sync::Mutex<mpsc::Receiver<ReadItem>>,
    reader_task: parking_lot::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

/// Default cap on one frame (16 MiB).
pub const DEFAULT_MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

impl StreamTransport {
    /// Frame messages over `reader`/`writer`; a line longer than `max_line_bytes` is a fatal error.
    pub fn new<R, W>(reader: R, writer: W, max_line_bytes: usize) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        let (tx, rx) = mpsc::channel(64);
        let task = tokio::spawn(read_loop(BufReader::new(reader), tx, max_line_bytes));
        Self {
            writer: tokio::sync::Mutex::new(Some(Box::new(writer))),
            rx: tokio::sync::Mutex::new(rx),
            reader_task: parking_lot::Mutex::new(Some(task)),
        }
    }

    /// Same as [`StreamTransport::new`] with the default frame cap.
    pub fn with_defaults<R, W>(reader: R, writer: W) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        Self::new(reader, writer, DEFAULT_MAX_LINE_BYTES)
    }

    /// Transport over this process's stdin/stdout (for servers spawned by an MCP client).
    pub fn stdio() -> Self {
        Self::with_defaults(tokio::io::stdin(), tokio::io::stdout())
    }
}

async fn read_loop<R: AsyncRead + Unpin>(mut reader: BufReader<R>, tx: mpsc::Sender<ReadItem>, max: usize) {
    let mut line: Vec<u8> = Vec::new();
    loop {
        let mut eof = false;
        loop {
            let buf = match reader.fill_buf().await {
                Ok(b) => b,
                Err(e) => {
                    let _ = tx.send(ReadItem::Fatal(McpError::Transport(format!("read failed: {e}")))).await;
                    return;
                }
            };
            if buf.is_empty() {
                eof = true;
                break;
            }
            match buf.iter().position(|&b| b == b'\n') {
                Some(i) => {
                    line.extend_from_slice(&buf[..i]);
                    reader.consume(i + 1);
                    break;
                }
                None => {
                    let n = buf.len();
                    line.extend_from_slice(buf);
                    reader.consume(n);
                }
            }
            if line.len() > max {
                let _ = tx.send(ReadItem::Fatal(McpError::Transport(format!("stdio message exceeded {max} bytes.")))).await;
                return;
            }
        }
        if line.len() > max {
            let _ = tx.send(ReadItem::Fatal(McpError::Transport(format!("stdio message exceeded {max} bytes.")))).await;
            return;
        }
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        if !line.iter().all(u8::is_ascii_whitespace) {
            let frame = match serde_json::from_slice::<Value>(&line) {
                Ok(v) => Inbound::Message(v),
                Err(_) => Inbound::Malformed(String::from_utf8_lossy(&line[..line.len().min(80)]).into_owned()),
            };
            if tx.send(ReadItem::Frame(frame)).await.is_err() {
                return;
            }
        }
        line.clear();
        if eof {
            return;
        }
    }
}

#[async_trait]
impl McpTransport for StreamTransport {
    async fn send(&self, message: Value) -> McpResult<()> {
        let mut line = serde_json::to_string(&message)?;
        line.push('\n');
        let mut guard = self.writer.lock().await;
        let w = guard.as_mut().ok_or_else(|| McpError::Transport("Cannot send message on closed transport.".into()))?;
        w.write_all(line.as_bytes()).await.map_err(|e| McpError::Transport(format!("write failed: {e}")))?;
        w.flush().await.map_err(|e| McpError::Transport(format!("write failed: {e}")))?;
        Ok(())
    }

    async fn recv(&self) -> McpResult<Option<Inbound>> {
        match self.rx.lock().await.recv().await {
            Some(ReadItem::Frame(f)) => Ok(Some(f)),
            Some(ReadItem::Fatal(e)) => Err(e),
            None => Ok(None),
        }
    }

    async fn close(&self) -> McpResult<()> {
        if let Some(mut w) = self.writer.lock().await.take() {
            let _ = w.shutdown().await;
        }
        if let Some(t) = self.reader_task.lock().take() {
            t.abort();
        }
        Ok(())
    }
}

impl Drop for StreamTransport {
    fn drop(&mut self) {
        if let Some(t) = self.reader_task.lock().take() {
            t.abort();
        }
    }
}

/// An in-memory pair of connected transports built on `tokio::io::duplex`: what one side sends the
/// other receives, framed exactly like stdio. Returns `(client_side, server_side)`.
pub fn duplex_pair() -> (Arc<StreamTransport>, Arc<StreamTransport>) {
    let (a, b) = tokio::io::duplex(1 << 20);
    let (ar, aw) = tokio::io::split(a);
    let (br, bw) = tokio::io::split(b);
    (Arc::new(StreamTransport::with_defaults(ar, aw)), Arc::new(StreamTransport::with_defaults(br, bw)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn duplex_roundtrip_and_framing() {
        let (a, b) = duplex_pair();
        a.send(json!({"jsonrpc":"2.0","method":"x","params":{"s":"line1\nline2"}})).await.unwrap();
        let got = b.recv().await.unwrap().unwrap();
        assert_eq!(got, Inbound::Message(json!({"jsonrpc":"2.0","method":"x","params":{"s":"line1\nline2"}})));
        b.send(json!({"a":1})).await.unwrap();
        assert_eq!(a.recv().await.unwrap(), Some(Inbound::Message(json!({"a":1}))));
    }

    #[tokio::test]
    async fn raw_framing_handles_crlf_blank_malformed_and_partial_tail() {
        let (mut w, r) = tokio::io::duplex(4096);
        let (_sink_r, sink_w) = tokio::io::duplex(64);
        let t = StreamTransport::with_defaults(r, sink_w);
        w.write_all(b"{\"a\":1}\r\n\n  \nnot json\n{\"b\":2}").await.unwrap();
        drop(w);
        assert_eq!(t.recv().await.unwrap(), Some(Inbound::Message(json!({"a":1}))));
        assert_eq!(t.recv().await.unwrap(), Some(Inbound::Malformed("not json".into())));
        assert_eq!(t.recv().await.unwrap(), Some(Inbound::Message(json!({"b":2}))));
        assert_eq!(t.recv().await.unwrap(), None);
    }

    #[tokio::test]
    async fn oversized_line_is_fatal() {
        let (mut w, r) = tokio::io::duplex(4096);
        let (_sink_r, sink_w) = tokio::io::duplex(64);
        let t = StreamTransport::new(r, sink_w, 16);
        w.write_all(&[b'x'; 64]).await.unwrap();
        let err = t.recv().await.unwrap_err();
        assert!(err.to_string().contains("exceeded 16 bytes"));
    }

    #[tokio::test]
    async fn close_signals_eof_to_peer_and_rejects_send() {
        let (a, b) = duplex_pair();
        a.close().await.unwrap();
        assert!(a.send(json!({})).await.is_err());
        assert_eq!(b.recv().await.unwrap(), None);
        a.close().await.unwrap();
    }
}
