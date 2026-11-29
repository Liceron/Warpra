//! A JSON-RPC peer: request/response correlation, inbound dispatch and cancellation.
//!
//! Both [`crate::McpClient`] and the per-connection server loop are a `Peer` plus a [`PeerHandler`].
//! A reader task owns the transport's receive side; outgoing requests register a oneshot in the
//! pending table, so any number of calls may be in flight and any of them may be cancelled.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::{oneshot, Notify};
use tokio_util::sync::CancellationToken;

use crate::error::{McpError, McpResult};
use crate::jsonrpc::{self, classify, codes, Incoming, JsonRpcError, RequestId};
use crate::transport::{Inbound, McpTransport};

/// Which side of the protocol this peer plays (affects how garbage input is answered).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerRole {
    /// Client: ignores malformed frames.
    Client,
    /// Server: answers malformed frames with `-32700` / `-32600`.
    Server,
}

/// An incoming request handed to a [`PeerHandler`].
pub struct IncomingRequest {
    /// Request id.
    pub id: RequestId,
    /// Method.
    pub method: String,
    /// Params.
    pub params: Option<Value>,
    /// Fires when the peer sends `notifications/cancelled` for this id or the connection drops.
    pub cancel: CancellationToken,
}

/// Application logic behind a peer.
#[async_trait]
pub trait PeerHandler: Send + Sync + 'static {
    /// Answer one request. The reply is dropped if `req.cancel` fires first.
    async fn on_request(&self, peer: &Peer, req: IncomingRequest) -> Result<Value, JsonRpcError>;
    /// Observe one notification (`notifications/cancelled` is already applied by the peer).
    async fn on_notification(&self, peer: &Peer, method: &str, params: Option<Value>);
    /// May the peer send JSON-RPC batches? (Only 2025-03-26 defines them.)
    fn allow_batch(&self) -> bool {
        false
    }
}

/// Per-call options.
#[derive(Clone, Default)]
pub struct RequestOptions {
    /// Give up after this long.
    pub timeout: Option<Duration>,
    /// Abort when this fires.
    pub cancel: Option<CancellationToken>,
    /// Suppress `notifications/cancelled` on timeout/cancel (initialize, discover, stateless HTTP).
    pub no_cancel_notification: bool,
}

/// How long a cancelled handler may keep running before it is aborted.
const CANCEL_GRACE: Duration = Duration::from_millis(500);

type Pending = HashMap<RequestId, oneshot::Sender<Result<Value, JsonRpcError>>>;

struct PeerInner {
    transport: Arc<dyn McpTransport>,
    role: PeerRole,
    next_id: AtomicI64,
    pending: Mutex<Pending>,
    inbound: Mutex<HashMap<RequestId, CancellationToken>>,
    closed: AtomicBool,
    closed_token: CancellationToken,
    inflight: AtomicUsize,
    idle: Notify,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

/// Counts one in-flight inbound request; dropping it wakes whoever waits for the peer to go idle.
struct InflightGuard(Peer);

impl InflightGuard {
    fn new(peer: &Peer) -> Self {
        peer.inner.inflight.fetch_add(1, Ordering::SeqCst);
        InflightGuard(peer.clone())
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.inner.inflight.fetch_sub(1, Ordering::SeqCst);
        self.0.inner.idle.notify_waiters();
    }
}

/// Handle to a running peer. Cloning is cheap.
#[derive(Clone)]
pub struct Peer {
    inner: Arc<PeerInner>,
}

impl Peer {
    /// Start the reader task over `transport`.
    pub fn start(transport: Arc<dyn McpTransport>, role: PeerRole, handler: Arc<dyn PeerHandler>) -> Peer {
        let peer = Peer {
            inner: Arc::new(PeerInner {
                transport,
                role,
                next_id: AtomicI64::new(1),
                pending: Mutex::new(HashMap::new()),
                inbound: Mutex::new(HashMap::new()),
                closed: AtomicBool::new(false),
                closed_token: CancellationToken::new(),
                inflight: AtomicUsize::new(0),
                idle: Notify::new(),
                task: Mutex::new(None),
            }),
        };
        let p = peer.clone();
        let task = tokio::spawn(async move { p.run(handler).await });
        *peer.inner.task.lock() = Some(task);
        peer
    }

    /// The underlying transport.
    pub fn transport(&self) -> &Arc<dyn McpTransport> {
        &self.inner.transport
    }

    /// True once the connection ended.
    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// Close the transport and stop the reader. Pending requests fail with [`McpError::Closed`].
    pub async fn close(&self) -> McpResult<()> {
        let r = self.inner.transport.close().await;
        self.shutdown_now();
        r
    }

    /// Abort the reader task and fail everything pending (also used on drop).
    pub fn shutdown_now(&self) {
        if let Some(t) = self.inner.task.lock().take() {
            t.abort();
        }
        self.mark_closed();
    }

    /// A token that fires when the connection ends.
    pub fn closed_token(&self) -> CancellationToken {
        self.inner.closed_token.clone()
    }

    fn mark_closed(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        self.inner.closed_token.cancel();
        self.inner.pending.lock().clear(); // dropping senders wakes waiters with Closed
        for (_, t) in self.inner.inbound.lock().drain() {
            t.cancel();
        }
    }

    async fn run(self, handler: Arc<dyn PeerHandler>) {
        loop {
            match self.inner.transport.recv().await {
                Ok(Some(Inbound::Message(v))) => self.dispatch(v, &handler).await,
                Ok(Some(Inbound::Malformed(excerpt))) => {
                    if self.inner.role == PeerRole::Server {
                        let e = JsonRpcError::new(codes::PARSE_ERROR, "Parse error");
                        self.send_raw(jsonrpc::response_err(None, &e)).await;
                    } else {
                        tracing::warn!(excerpt = %excerpt, "ignoring malformed MCP frame");
                    }
                }
                Ok(None) => {
                    // Clean end of input: a server finishes the requests it already accepted and writes
                    // their replies (`echo '<request>' | server` must still answer) before it stops.
                    if self.inner.role == PeerRole::Server {
                        self.wait_idle().await;
                    }
                    break;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "MCP transport receive failed");
                    break;
                }
            }
        }
        self.mark_closed();
    }

    async fn wait_idle(&self) {
        loop {
            let notified = self.inner.idle.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.inner.inflight.load(Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }

    async fn send_raw(&self, v: Value) {
        if let Err(e) = self.inner.transport.send(v).await {
            tracing::debug!(error = %e, "failed to send MCP message");
        }
    }

    async fn dispatch(&self, v: Value, handler: &Arc<dyn PeerHandler>) {
        if let Value::Array(items) = v {
            self.dispatch_batch(items, handler).await;
            return;
        }
        match classify(&v) {
            Ok(Incoming::Request { id, method, params }) => {
                let (peer, handler) = (self.clone(), handler.clone());
                let guard = InflightGuard::new(self);
                tokio::spawn(async move {
                    let _guard = guard;
                    if let Some(resp) = peer.process_request(&handler, id, method, params).await {
                        peer.send_raw(resp).await;
                    }
                });
            }
            Ok(Incoming::Notification { method, params }) => self.handle_notification(handler, method, params).await,
            Ok(Incoming::Response { id, outcome }) => self.resolve(id, outcome),
            Err(e) => {
                if self.inner.role == PeerRole::Server {
                    self.send_raw(jsonrpc::response_err(None, &e)).await;
                } else {
                    tracing::warn!(error = %e.message, "ignoring invalid MCP message");
                }
            }
        }
    }

    async fn dispatch_batch(&self, items: Vec<Value>, handler: &Arc<dyn PeerHandler>) {
        if self.inner.role == PeerRole::Client {
            for item in items {
                if item.is_array() {
                    continue;
                }
                Box::pin(self.dispatch(item, handler)).await;
            }
            return;
        }
        if items.is_empty() || !handler.allow_batch() {
            let msg = if items.is_empty() { "Invalid Request: empty batch." } else { "JSON-RPC batching is not supported by the negotiated protocol version." };
            self.send_raw(jsonrpc::response_err(None, &JsonRpcError::new(codes::INVALID_REQUEST, msg))).await;
            return;
        }
        let (peer, handler) = (self.clone(), handler.clone());
        let guard = InflightGuard::new(self);
        tokio::spawn(async move {
            let _guard = guard;
            let mut futs = Vec::new();
            for item in items {
                match classify(&item) {
                    Ok(Incoming::Request { id, method, .. }) if method == "initialize" => {
                        let e = JsonRpcError::new(codes::INVALID_REQUEST, "The initialize request must not be part of a batch.");
                        let resp = jsonrpc::response_err(Some(&id), &e);
                        futs.push(tokio::spawn(async move { Some(resp) }));
                    }
                    Ok(Incoming::Request { id, method, params }) => {
                        let (p, h) = (peer.clone(), handler.clone());
                        futs.push(tokio::spawn(async move { p.process_request(&h, id, method, params).await }));
                    }
                    Ok(Incoming::Notification { method, params }) => peer.handle_notification(&handler, method, params).await,
                    Ok(Incoming::Response { id, outcome }) => peer.resolve(id, outcome),
                    Err(e) => {
                        let resp = jsonrpc::response_err(None, &e);
                        futs.push(tokio::spawn(async move { Some(resp) }));
                    }
                }
            }
            let mut out = Vec::new();
            for f in futs {
                if let Ok(Some(r)) = f.await {
                    out.push(r);
                }
            }
            if !out.is_empty() {
                peer.send_raw(Value::Array(out)).await;
            }
        });
    }

    async fn handle_notification(&self, handler: &Arc<dyn PeerHandler>, method: String, params: Option<Value>) {
        if method == "notifications/cancelled" {
            if let Some(id) = params.as_ref().and_then(|p| p.get("requestId")).and_then(RequestId::from_value) {
                if let Some(t) = self.inner.inbound.lock().get(&id) {
                    t.cancel();
                }
            }
        }
        handler.on_notification(self, &method, params).await;
    }

    fn resolve(&self, id: Option<RequestId>, outcome: Result<Value, JsonRpcError>) {
        let Some(id) = id else {
            tracing::warn!("MCP response without an id ignored");
            return;
        };
        match self.inner.pending.lock().remove(&id) {
            Some(tx) => {
                let _ = tx.send(outcome);
            }
            None => tracing::debug!(%id, "late or unknown MCP response dropped"),
        }
    }

    async fn process_request(&self, handler: &Arc<dyn PeerHandler>, id: RequestId, method: String, params: Option<Value>) -> Option<Value> {
        let token = CancellationToken::new();
        self.inner.inbound.lock().insert(id.clone(), token.clone());
        let req = IncomingRequest { id: id.clone(), method, params, cancel: token.clone() };
        let (peer, h) = (self.clone(), handler.clone());
        let mut task = tokio::spawn(async move { h.on_request(&peer, req).await });
        let out = tokio::select! {
            r = &mut task => Some(match r {
                Ok(o) => o,
                Err(_) => Err(JsonRpcError::internal()),
            }),
            _ = token.cancelled() => {
                // The handler sees its token fire; give it a moment to stop cooperatively, then abort.
                if tokio::time::timeout(CANCEL_GRACE, &mut task).await.is_err() {
                    task.abort();
                }
                None
            }
        };
        self.inner.inbound.lock().remove(&id);
        let out = out?;
        Some(match out {
            Ok(result) => jsonrpc::response_ok(&id, result),
            Err(e) => jsonrpc::response_err(Some(&id), &e),
        })
    }

    /// Send a notification.
    pub async fn notify(&self, method: &str, params: Option<Value>) -> McpResult<()> {
        if self.is_closed() {
            return Err(McpError::Closed);
        }
        self.inner.transport.send(jsonrpc::notification(method, params)).await
    }

    /// Send a request and wait for its result.
    pub async fn request(&self, method: &str, params: Option<Value>, opts: &RequestOptions) -> McpResult<Value> {
        if self.is_closed() {
            return Err(McpError::Closed);
        }
        let id = RequestId::Number(self.inner.next_id.fetch_add(1, Ordering::SeqCst));
        let (tx, rx) = oneshot::channel();
        self.inner.pending.lock().insert(id.clone(), tx);
        let msg = jsonrpc::request(&id, method, params);
        let transport = self.inner.transport.clone();
        let fut = async move {
            transport.send(msg).await?;
            match rx.await {
                Ok(Ok(v)) => Ok(v),
                Ok(Err(e)) => Err(McpError::JsonRpc(e)),
                Err(_) => Err(McpError::Closed),
            }
        };
        let deadline = async {
            match opts.timeout {
                Some(d) => tokio::time::sleep(d).await,
                None => std::future::pending::<()>().await,
            }
        };
        let cancelled = async {
            match &opts.cancel {
                Some(t) => t.cancelled().await,
                None => std::future::pending::<()>().await,
            }
        };
        let outcome = tokio::select! {
            r = fut => return self.finish(&id, r),
            _ = deadline => McpError::Timeout { method: method.to_string(), seconds: opts.timeout.map(|d| d.as_secs_f64()).unwrap_or(0.0) },
            _ = cancelled => McpError::Cancelled(method.to_string()),
        };
        self.abandon(&id, opts).await;
        Err(outcome)
    }

    fn finish(&self, id: &RequestId, r: McpResult<Value>) -> McpResult<Value> {
        if r.is_err() {
            self.inner.pending.lock().remove(id);
        }
        r
    }

    async fn abandon(&self, id: &RequestId, opts: &RequestOptions) {
        self.inner.pending.lock().remove(id);
        self.inner.transport.cancel_request(id);
        if !opts.no_cancel_notification {
            let params = json!({"requestId": id.to_value(), "reason": "client cancelled or timed out"});
            let _ = self.notify("notifications/cancelled", Some(params)).await;
        }
    }
}
