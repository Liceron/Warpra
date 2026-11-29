//! Deterministic fakes for tests: [`FakeChatModel`] (a scripted chat model) and
//! [`FakeEmbeddings`] (hash-based vectors).
//!
//! ```
//! use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message, ToolCall};
//! use nexura_llm::fake::{FakeChatModel, Response};
//!
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let model = FakeChatModel::new(vec![
//!     Response::tool_calls(vec![ToolCall::new("c1", "search", serde_json::json!({"q": "rust"}))]),
//!     Response::text("done"),
//! ]);
//! let ctx = ExecutionContext::new();
//! let req = GenerationRequest::new(vec![Message::user("hi")]);
//! assert!(model.generate(req.clone(), &ctx).await.unwrap().message.has_tool_calls());
//! assert_eq!(model.generate(req, &ctx).await.unwrap().message.text(), "done");
//! assert_eq!(model.call_count(), 2);
//! # });
//! ```

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{
    BoxDeltaStream, ChatModel, EmbedPurpose, EmbeddingModel, EmbeddingResult, ExecutionContext, GenerationRequest, Message,
    ModelResponse, NexuraError, ProviderCapabilities, Result, ToolCall, Usage,
};
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::util::{cancellable_sleep, response_to_deltas};

/// Builds a fresh [`NexuraError`] each time a scripted failure fires (errors are not `Clone`).
pub type ErrorFactory = Arc<dyn Fn() -> NexuraError + Send + Sync>;

#[derive(Clone)]
enum Kind {
    Message(Message),
    Error(ErrorFactory),
    PartialThenError { text: String, error: ErrorFactory },
}

/// One scripted reply of a [`FakeChatModel`].
///
/// Build with [`Response::text`], [`Response::tool_calls`], [`Response::error`] and friends, then
/// refine with the `with_*` methods.
#[derive(Clone)]
pub struct Response {
    kind: Kind,
    usage: Option<Usage>,
    finish_reason: Option<String>,
    response_id: Option<String>,
    response_model: Option<String>,
    delay: Duration,
    chunk_delay: Duration,
}

impl Response {
    fn from_kind(kind: Kind) -> Self {
        let finish_reason = match &kind {
            Kind::Message(m) if m.has_tool_calls() => Some("tool_calls".to_string()),
            Kind::Message(_) => Some("stop".to_string()),
            _ => None,
        };
        Self { kind, usage: None, finish_reason, response_id: None, response_model: None, delay: Duration::ZERO, chunk_delay: Duration::ZERO }
    }

    /// An assistant text reply.
    pub fn text(text: impl Into<String>) -> Self {
        Self::from_kind(Kind::Message(Message::assistant(text)))
    }

    /// An assistant reply that only calls tools.
    pub fn tool_calls(calls: Vec<ToolCall>) -> Self {
        Self::from_kind(Kind::Message(Message::assistant_tool_calls(None, calls)))
    }

    /// An assistant reply with both text and tool calls.
    pub fn text_and_tool_calls(text: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self::from_kind(Kind::Message(Message::assistant_tool_calls(Some(text.into()), calls)))
    }

    /// An arbitrary assistant message.
    pub fn message(message: Message) -> Self {
        Self::from_kind(Kind::Message(message))
    }

    /// A complete [`ModelResponse`] (message, usage, finish reason and ids are all kept).
    pub fn model_response(r: ModelResponse) -> Self {
        let mut s = Self::from_kind(Kind::Message(r.message));
        s.usage = r.usage;
        s.finish_reason = r.finish_reason;
        s.response_id = r.response_id;
        s.response_model = r.response_model;
        s
    }

    /// Fail with the error built by `factory`. For `stream`, the failure happens when the stream
    /// is opened, before any delta.
    pub fn error(factory: impl Fn() -> NexuraError + Send + Sync + 'static) -> Self {
        Self::from_kind(Kind::Error(Arc::new(factory)))
    }

    /// Stream `text` as deltas and then fail with `factory`'s error (a mid-stream failure).
    /// `generate` simply fails.
    pub fn partial_then_error(text: impl Into<String>, factory: impl Fn() -> NexuraError + Send + Sync + 'static) -> Self {
        Self::from_kind(Kind::PartialThenError { text: text.into(), error: Arc::new(factory) })
    }

    /// A retryable `ProviderServerError` with the given HTTP status.
    pub fn server_error(status: u16) -> Self {
        Self::error(move || NexuraError::ProviderServer { provider: "fake".into(), status, message: "scripted server error".into() })
    }

    /// A retryable rate-limit error, optionally carrying a `retry_after` hint.
    pub fn rate_limited(retry_after: Option<Duration>) -> Self {
        Self::error(move || NexuraError::ProviderRateLimited {
            provider: "fake".into(),
            message: "scripted rate limit".into(),
            retry_after,
            quota_exceeded: false,
        })
    }

    /// A non-retryable quota-exhausted 429.
    pub fn quota_exceeded() -> Self {
        Self::error(|| NexuraError::ProviderRateLimited {
            provider: "fake".into(),
            message: "scripted quota exceeded".into(),
            retry_after: None,
            quota_exceeded: true,
        })
    }

    /// A retryable provider timeout.
    pub fn timeout() -> Self {
        Self::error(|| NexuraError::ProviderTimeout { provider: "fake".into(), seconds: 1.0 })
    }

    /// A non-retryable authentication failure.
    pub fn auth_error() -> Self {
        Self::error(|| NexuraError::ProviderAuth { provider: "fake".into(), message: "scripted auth failure".into() })
    }

    /// A non-retryable 4xx rejection.
    pub fn client_error(status: u16) -> Self {
        Self::error(move || NexuraError::ProviderClient {
            provider: "fake".into(),
            status,
            message: "scripted client error".into(),
            code: None,
        })
    }

    /// A non-retryable context-length error.
    pub fn context_length() -> Self {
        Self::error(|| NexuraError::ProviderContextLength { provider: "fake".into(), message: "scripted context length".into() })
    }

    /// Attach usage to the reply.
    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Attach `Usage::new(prompt, completion)` to the reply.
    pub fn with_tokens(self, prompt: u64, completion: u64) -> Self {
        self.with_usage(Usage::new(prompt, completion))
    }

    /// Wait this long (tokio time, cancellable) before replying; for streams, before the first delta.
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Wait this long between streamed deltas.
    pub fn with_chunk_delay(mut self, delay: Duration) -> Self {
        self.chunk_delay = delay;
        self
    }

    /// Override the finish reason (`stop` / `tool_calls` by default).
    pub fn with_finish_reason(mut self, reason: impl Into<String>) -> Self {
        self.finish_reason = Some(reason.into());
        self
    }

    /// Set the provider response id.
    pub fn with_response_id(mut self, id: impl Into<String>) -> Self {
        self.response_id = Some(id.into());
        self
    }

    /// Set the provider-reported response model.
    pub fn with_response_model(mut self, model: impl Into<String>) -> Self {
        self.response_model = Some(model.into());
        self
    }

    /// Attach opaque provider data (a JSON object) to the assistant message.
    pub fn with_provider_data(mut self, data: Value) -> Self {
        if let Kind::Message(m) = &mut self.kind {
            m.provider_data = Some(data);
        }
        self
    }
}

impl From<&str> for Response {
    fn from(s: &str) -> Self {
        Response::text(s)
    }
}

impl From<String> for Response {
    fn from(s: String) -> Self {
        Response::text(s)
    }
}

impl From<Vec<ToolCall>> for Response {
    fn from(calls: Vec<ToolCall>) -> Self {
        Response::tool_calls(calls)
    }
}

impl From<ModelResponse> for Response {
    fn from(r: ModelResponse) -> Self {
        Response::model_response(r)
    }
}

/// One request seen by a [`FakeChatModel`].
#[derive(Debug, Clone)]
pub struct RecordedCall {
    /// The request exactly as received.
    pub request: GenerationRequest,
    /// True when it arrived through `stream`, false for `generate`.
    pub streamed: bool,
    /// `ExecutionContext::run_id` of the call.
    pub run_id: Option<String>,
}

type Handler = Arc<dyn Fn(&GenerationRequest) -> Response + Send + Sync>;

struct State {
    queue: VecDeque<Response>,
    last: Option<Response>,
    calls: Vec<RecordedCall>,
}

/// A deterministic, scripted [`ChatModel`] that records every request.
///
/// Replies come from a queue in order. When the queue runs dry the call fails with
/// `NexuraError::Other` (so a test notices unexpected extra calls) unless
/// [`repeat_last`](Self::repeat_last) is set. [`from_fn`](Self::from_fn) computes replies from the request.
/// `stream` replays the same reply as a realistic delta sequence (text chunks, tool-call fragments,
/// usage, finish); see [`response_to_deltas`].
pub struct FakeChatModel {
    id: String,
    caps: ProviderCapabilities,
    chunk_size: usize,
    repeat_last: bool,
    default_usage: Option<Usage>,
    handler: Option<Handler>,
    state: Mutex<State>,
}

/// Alias: Python's `FakeModel` / `ScriptedModel`.
pub type ScriptedModel = FakeChatModel;

impl FakeChatModel {
    /// A model that returns `responses` in order. Items may be [`Response`]s, `&str`s or `Vec<ToolCall>`.
    pub fn new<I>(responses: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<Response>,
    {
        Self {
            id: "fake-chat".into(),
            caps: ProviderCapabilities::full_chat(),
            chunk_size: 8,
            repeat_last: false,
            default_usage: None,
            handler: None,
            state: Mutex::new(State { queue: responses.into_iter().map(Into::into).collect(), last: None, calls: Vec::new() }),
        }
    }

    /// A model that answers every call with the same text.
    pub fn always(text: impl Into<String>) -> Self {
        Self::new([Response::text(text)]).repeat_last()
    }

    /// A model that computes each reply from the request.
    pub fn from_fn(f: impl Fn(&GenerationRequest) -> Response + Send + Sync + 'static) -> Self {
        let mut m = Self::new(Vec::<Response>::new());
        m.handler = Some(Arc::new(f));
        m
    }

    /// A model that calls the same tool on every turn forever (to test turn limits).
    pub fn endless_tool_calls(name: impl Into<String>, arguments: Value) -> Self {
        let name = name.into();
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        Self::from_fn(move |_| {
            let n = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Response::tool_calls(vec![ToolCall::new(format!("call_{n}"), name.clone(), arguments.clone())])
        })
    }

    /// Set the id returned by `model_id` (use a priced id such as `gpt-4o` to exercise cost code).
    pub fn with_model_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// Override the advertised capabilities.
    pub fn with_capabilities(mut self, caps: ProviderCapabilities) -> Self {
        self.caps = caps;
        self
    }

    /// Characters per streamed text chunk and per tool-argument fragment (default 8).
    pub fn with_chunk_size(mut self, size: usize) -> Self {
        self.chunk_size = size.max(1);
        self
    }

    /// Keep answering with the last reply once the script runs out.
    pub fn repeat_last(mut self) -> Self {
        self.repeat_last = true;
        self
    }

    /// Usage attached to every reply that does not carry its own.
    pub fn with_default_usage(mut self, usage: Usage) -> Self {
        self.default_usage = Some(usage);
        self
    }

    /// Append a reply to the script.
    pub fn push(&self, response: impl Into<Response>) {
        self.state.lock().queue.push_back(response.into());
    }

    /// Replies still queued.
    pub fn remaining(&self) -> usize {
        self.state.lock().queue.len()
    }

    /// Every call so far, in order.
    pub fn calls(&self) -> Vec<RecordedCall> {
        self.state.lock().calls.clone()
    }

    /// Every request so far, in order.
    pub fn requests(&self) -> Vec<GenerationRequest> {
        self.state.lock().calls.iter().map(|c| c.request.clone()).collect()
    }

    /// The most recent request.
    pub fn last_request(&self) -> Option<GenerationRequest> {
        self.state.lock().calls.last().map(|c| c.request.clone())
    }

    /// Number of calls (generate and stream) so far.
    pub fn call_count(&self) -> usize {
        self.state.lock().calls.len()
    }

    /// Forget recorded calls (the script position is kept).
    pub fn clear_calls(&self) {
        self.state.lock().calls.clear();
    }

    fn next(&self, request: &GenerationRequest, streamed: bool, ctx: &ExecutionContext) -> Result<Response> {
        let mut st = self.state.lock();
        st.calls.push(RecordedCall { request: request.clone(), streamed, run_id: ctx.run_id.clone() });
        if let Some(h) = &self.handler {
            let h = h.clone();
            drop(st);
            return Ok(h(request));
        }
        if let Some(r) = st.queue.pop_front() {
            if self.repeat_last {
                st.last = Some(r.clone());
            }
            return Ok(r);
        }
        if self.repeat_last {
            if let Some(r) = &st.last {
                return Ok(r.clone());
            }
        }
        Err(NexuraError::Other(format!("FakeChatModel '{}': script exhausted after {} call(s)", self.id, st.calls.len())))
    }

    fn finish(&self, r: &Response, message: Message) -> ModelResponse {
        ModelResponse {
            message,
            usage: r.usage.clone().or_else(|| self.default_usage.clone()),
            finish_reason: r.finish_reason.clone(),
            response_id: r.response_id.clone(),
            response_model: r.response_model.clone(),
        }
    }
}

#[async_trait]
impl ChatModel for FakeChatModel {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.caps
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let r = self.next(&request, false, ctx)?;
        cancellable_sleep(r.delay, ctx).await?;
        match &r.kind {
            Kind::Message(m) => Ok(self.finish(&r, m.clone())),
            Kind::Error(f) => Err(f()),
            Kind::PartialThenError { error, .. } => Err(error()),
        }
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        if !self.caps.can_stream {
            return Err(NexuraError::Capability { provider: self.id.clone(), capability: "stream".into() });
        }
        let r = self.next(&request, true, ctx)?;
        cancellable_sleep(r.delay, ctx).await?;
        let (deltas, tail_error) = match &r.kind {
            Kind::Error(f) => return Err(f()),
            Kind::Message(m) => (response_to_deltas(&self.finish(&r, m.clone()), self.chunk_size), None),
            Kind::PartialThenError { text, error } => {
                let partial = ModelResponse::text(text.clone());
                let mut d = response_to_deltas(&partial, self.chunk_size);
                d.pop(); // no Finish: the stream dies first
                (d, Some(error.clone()))
            }
        };
        let chunk_delay = r.chunk_delay;
        let ctx = ctx.clone();
        let id = self.id.clone();
        Ok(Box::pin(async_stream::try_stream! {
            for (i, d) in deltas.into_iter().enumerate() {
                if i > 0 && !chunk_delay.is_zero() {
                    cancellable_sleep(chunk_delay, &ctx).await.map_err(|_| NexuraError::StreamCancelled(format!("stream of '{id}' cancelled")))?;
                }
                if ctx.is_cancelled() {
                    Err(NexuraError::StreamCancelled(format!("stream of '{id}' cancelled")))?;
                }
                yield d;
            }
            if let Some(e) = tail_error {
                Err(e())?;
            }
        }))
    }
}

/// Deterministic hash-based embeddings.
///
/// Each lowercase alphanumeric token is hashed (SHA-256) onto one dimension with a sign, the bag is
/// summed and L2-normalised. The same text always gives the same vector, and texts that share tokens
/// have positive cosine similarity. Not semantically meaningful; made for tests.
pub struct FakeEmbeddings {
    id: String,
    dims: usize,
    calls: Mutex<Vec<Vec<String>>>,
}

impl FakeEmbeddings {
    /// Embeddings with `dims` dimensions (at least 1).
    pub fn new(dims: usize) -> Self {
        Self { id: "fake-embedding".into(), dims: dims.max(1), calls: Mutex::new(Vec::new()) }
    }

    /// Set the id returned by `model_id`.
    pub fn with_model_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// Texts of every `embed` call so far.
    pub fn calls(&self) -> Vec<Vec<String>> {
        self.calls.lock().clone()
    }

    /// The vector for `text` (no call is recorded).
    pub fn vector_for(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dims];
        let mut any = false;
        for tok in tokens(text) {
            any = true;
            let (idx, sign) = self.slot(tok.as_bytes());
            v[idx] += sign;
        }
        if !any {
            // No tokens (empty or punctuation only): hash the raw text so the vector is still stable.
            let (idx, sign) = self.slot(text.as_bytes());
            v[idx] += sign;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            // Tokens cancelled each other exactly; fall back to the first hashed slot.
            let (idx, _) = self.slot(text.as_bytes());
            v[idx] = 1.0;
        }
        v
    }

    fn slot(&self, bytes: &[u8]) -> (usize, f32) {
        let digest = Sha256::digest(bytes);
        let n = u64::from_be_bytes(digest[..8].try_into().expect("8 bytes"));
        let sign = if digest[8] & 1 == 0 { 1.0 } else { -1.0 };
        ((n % self.dims as u64) as usize, sign)
    }
}

fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).map(|s| s.to_lowercase())
}

impl Default for FakeEmbeddings {
    fn default() -> Self {
        Self::new(128)
    }
}

#[async_trait]
impl EmbeddingModel for FakeEmbeddings {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn dimensions(&self) -> Option<usize> {
        Some(self.dims)
    }

    async fn embed(&self, texts: &[String], _purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        ctx.check_cancelled()?;
        self.calls.lock().push(texts.to_vec());
        let vectors = texts.iter().map(|t| self.vector_for(t)).collect();
        let prompt: u64 = texts.iter().map(|t| tokens(t).count().max(1) as u64).sum();
        Ok(EmbeddingResult {
            vectors,
            usage: Some(Usage { prompt_tokens: Some(prompt), total_tokens: Some(prompt), ..Usage::default() }),
            model: Some(self.id.clone()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use nexura_core::{collect_stream, StreamDelta};
    use serde_json::json;

    fn req(text: &str) -> GenerationRequest {
        GenerationRequest::new(vec![Message::user(text)])
    }

    #[tokio::test]
    async fn scripted_in_order_and_records() {
        let m = FakeChatModel::new(["one", "two"]);
        let ctx = ExecutionContext::new().with_run_id("r1");
        assert_eq!(m.generate(req("a"), &ctx).await.unwrap().message.text(), "one");
        assert_eq!(m.generate(req("b"), &ctx).await.unwrap().message.text(), "two");
        assert_eq!(m.call_count(), 2);
        assert_eq!(m.requests()[1].messages[0].text(), "b");
        assert_eq!(m.calls()[0].run_id.as_deref(), Some("r1"));
        assert!(!m.calls()[0].streamed);
        assert_eq!(m.remaining(), 0);
        let err = m.generate(req("c"), &ctx).await.unwrap_err();
        assert!(err.to_string().contains("script exhausted"));
    }

    #[tokio::test]
    async fn repeat_last_and_always() {
        let m = FakeChatModel::always("hey");
        let ctx = ExecutionContext::new();
        for _ in 0..3 {
            assert_eq!(m.generate(req("x"), &ctx).await.unwrap().message.text(), "hey");
        }
    }

    #[tokio::test]
    async fn from_fn_sees_request() {
        let m = FakeChatModel::from_fn(|r| Response::text(format!("echo:{}", r.messages.last().unwrap().text())));
        let out = m.generate(req("ping"), &ExecutionContext::new()).await.unwrap();
        assert_eq!(out.message.text(), "echo:ping");
    }

    #[tokio::test]
    async fn endless_tool_calls_have_unique_ids() {
        let m = FakeChatModel::endless_tool_calls("ping", json!({}));
        let ctx = ExecutionContext::new();
        let a = m.generate(req("x"), &ctx).await.unwrap();
        let b = m.generate(req("x"), &ctx).await.unwrap();
        assert_ne!(a.message.tool_calls[0].id, b.message.tool_calls[0].id);
        assert_eq!(a.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    async fn error_responses_have_expected_classification() {
        let m = FakeChatModel::new(vec![
            Response::server_error(503),
            Response::rate_limited(Some(Duration::from_secs(2))),
            Response::quota_exceeded(),
            Response::auth_error(),
            Response::client_error(400),
            Response::timeout(),
            Response::context_length(),
        ]);
        let ctx = ExecutionContext::new();
        let mut got = Vec::new();
        for _ in 0..7 {
            let e = m.generate(req("x"), &ctx).await.unwrap_err();
            got.push((e.code(), e.is_retryable(), e.retry_after()));
        }
        assert_eq!(got[0], ("PROVIDER_SERVER_ERROR", true, None));
        assert_eq!(got[1], ("PROVIDER_RATE_LIMITED", true, Some(Duration::from_secs(2))));
        assert_eq!(got[2], ("PROVIDER_QUOTA_EXCEEDED", false, None));
        assert!(!got[3].1);
        assert!(!got[4].1);
        assert!(got[5].1);
        assert_eq!(got[6].0, "PROVIDER_CONTEXT_LENGTH");
    }

    #[tokio::test(start_paused = true)]
    async fn delay_uses_tokio_time() {
        let m = FakeChatModel::new([Response::text("slow").with_delay(Duration::from_secs(5))]);
        let start = tokio::time::Instant::now();
        m.generate(req("x"), &ExecutionContext::new()).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn delay_is_cancellable() {
        let m = FakeChatModel::new([Response::text("slow").with_delay(Duration::from_secs(60))]);
        let ctx = ExecutionContext::new();
        let c = ctx.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            c.cancel();
        });
        let err = m.generate(req("x"), &ctx).await.unwrap_err();
        assert!(matches!(err, NexuraError::Cancelled));
    }

    #[tokio::test]
    async fn stream_text_is_chunked_and_round_trips() {
        let m = FakeChatModel::new([Response::text("hello streaming world").with_tokens(3, 4).with_response_id("r-9")]).with_chunk_size(5);
        let s = m.stream(req("x"), &ExecutionContext::new()).await.unwrap();
        let deltas: Vec<_> = s.map(|d| d.unwrap()).collect().await;
        let texts: Vec<&str> = deltas.iter().filter_map(|d| if let StreamDelta::TextDelta { text } = d { Some(text.as_str()) } else { None }).collect();
        assert_eq!(texts, vec!["hello", " stre", "aming", " worl", "d"]);
        assert!(matches!(deltas[deltas.len() - 2], StreamDelta::Usage { .. }));
        assert!(matches!(deltas.last(), Some(StreamDelta::Finish { reason: Some(r), response_id: Some(id), .. }) if r == "stop" && id == "r-9"));
        assert!(m.calls()[0].streamed);

        let m2 = FakeChatModel::new([Response::text("hello streaming world").with_tokens(3, 4)]).with_chunk_size(5);
        let s = m2.stream(req("x"), &ExecutionContext::new()).await.unwrap();
        let r = collect_stream(s).await.unwrap();
        assert_eq!(r.message.text(), "hello streaming world");
        assert_eq!(r.usage, Some(Usage::new(3, 4)));
    }

    #[tokio::test]
    async fn stream_tool_call_fragments_reassemble() {
        let call = ToolCall::new("c1", "get_weather", json!({"city": "Paris", "units": "metric"}));
        let m = FakeChatModel::new([Response::tool_calls(vec![call.clone()])]).with_chunk_size(6);
        let s = m.stream(req("x"), &ExecutionContext::new()).await.unwrap();
        let deltas: Vec<_> = s.map(|d| d.unwrap()).collect().await;
        let frags: Vec<_> = deltas.iter().filter(|d| matches!(d, StreamDelta::ToolCallDelta { .. })).collect();
        assert!(frags.len() > 2, "arguments must be fragmented");
        match frags[0] {
            StreamDelta::ToolCallDelta { id, name, .. } => {
                assert_eq!(id.as_deref(), Some("c1"));
                assert_eq!(name.as_deref(), Some("get_weather"));
            }
            _ => unreachable!(),
        }
        match frags[1] {
            StreamDelta::ToolCallDelta { id, name, .. } => assert!(id.is_none() && name.is_none()),
            _ => unreachable!(),
        }
        let r = collect_stream(Box::pin(futures::stream::iter(deltas.into_iter().map(Ok)))).await.unwrap();
        assert_eq!(r.message.tool_calls[0].name, "get_weather");
        assert_eq!(r.message.tool_calls[0].arguments, call.arguments);
        assert_eq!(r.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    async fn stream_error_before_and_after_content() {
        let m = FakeChatModel::new([Response::server_error(500), Response::partial_then_error("abcdefghijkl", || NexuraError::Http("boom".into()))]).with_chunk_size(4);
        let ctx = ExecutionContext::new();
        assert!(m.stream(req("x"), &ctx).await.is_err());
        let mut s = m.stream(req("x"), &ctx).await.unwrap();
        let mut seen = 0;
        let mut failed = false;
        while let Some(d) = s.next().await {
            match d {
                Ok(_) => seen += 1,
                Err(_) => failed = true,
            }
        }
        assert_eq!(seen, 3);
        assert!(failed);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_chunk_delay() {
        let m = FakeChatModel::new([Response::text("abcdefgh").with_chunk_delay(Duration::from_secs(1))]).with_chunk_size(4);
        let start = tokio::time::Instant::now();
        let s = m.stream(req("x"), &ExecutionContext::new()).await.unwrap();
        let n = s.count().await;
        assert_eq!(n, 3); // 2 text chunks + finish
        assert_eq!(start.elapsed(), Duration::from_secs(2));
    }

    #[tokio::test]
    async fn stream_cancel_mid_way() {
        let m = FakeChatModel::new([Response::text("abcdefghijklmnop")]).with_chunk_size(2);
        let ctx = ExecutionContext::new();
        let mut s = m.stream(req("x"), &ctx).await.unwrap();
        s.next().await.unwrap().unwrap();
        ctx.cancel.cancel();
        let e = s.next().await.unwrap().unwrap_err();
        assert!(matches!(e, NexuraError::StreamCancelled(_)));
    }

    #[tokio::test]
    async fn provider_data_and_capabilities() {
        let m = FakeChatModel::new([Response::text("x").with_provider_data(json!({"thinking": [1]}))])
            .with_capabilities(ProviderCapabilities { can_stream: false, ..ProviderCapabilities::full_chat() });
        assert!(matches!(m.stream(req("x"), &ExecutionContext::new()).await, Err(NexuraError::Capability { .. })));
        let r = m.generate(req("x"), &ExecutionContext::new()).await.unwrap();
        assert_eq!(r.message.provider_data, Some(json!({"thinking": [1]})));
    }

    #[tokio::test]
    async fn default_usage_applies_only_when_missing() {
        let m = FakeChatModel::new([Response::text("a"), Response::text("b").with_tokens(1, 1)]).with_default_usage(Usage::new(9, 9));
        let ctx = ExecutionContext::new();
        assert_eq!(m.generate(req("x"), &ctx).await.unwrap().usage, Some(Usage::new(9, 9)));
        assert_eq!(m.generate(req("x"), &ctx).await.unwrap().usage, Some(Usage::new(1, 1)));
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[tokio::test]
    async fn embeddings_deterministic_and_similar() {
        let e = FakeEmbeddings::new(256);
        let ctx = ExecutionContext::new();
        let r = e
            .embed(&["The quick brown fox".into(), "the QUICK brown fox!".into(), "completely unrelated zebra words".into()], EmbedPurpose::Document, &ctx)
            .await
            .unwrap();
        assert_eq!(r.vectors.len(), 3);
        assert_eq!(r.vectors[0].len(), 256);
        assert_eq!(r.vectors[0], r.vectors[1], "case and punctuation insensitive");
        assert_eq!(e.vector_for("The quick brown fox"), r.vectors[0]);
        let norm: f32 = r.vectors[0].iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-5);
        let near = e.vector_for("quick brown fox jumps");
        assert!(cosine(&r.vectors[0], &near) > 0.5);
        assert!(cosine(&r.vectors[0], &r.vectors[2]).abs() < 0.5);
        assert_eq!(e.calls().len(), 1);
        assert_eq!(e.dimensions(), Some(256));
        assert_eq!(e.embed_query("fox", &ctx).await.unwrap().len(), 256);
    }

    #[test]
    fn embeddings_handle_empty_text() {
        let e = FakeEmbeddings::new(16);
        let v = e.vector_for("");
        assert_eq!(v, e.vector_for(""));
        assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
