#![allow(dead_code)]
//! Test helpers: a scripted chat model (no network) and small tool builders.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{
    collect_stream, BoxDeltaStream, ChatModel, ExecutionContext, FnTool, GenerationRequest, Message, ModelResponse, NexuraError, ProviderCapabilities,
    Result, StreamDelta, Tool, ToolCall, ToolEffect, ToolOutput, ToolSpec, Usage,
};
use nexura_agents::{RunEvent, RunEventType, RunResult};
use parking_lot::Mutex;
use serde_json::{json, Value};

#[allow(clippy::large_enum_variant)]
pub enum Turn {
    Resp(ModelResponse),
    Stream(Vec<StreamDelta>),
    Err(NexuraError),
    Hang,
}

pub struct ScriptedModel {
    id: String,
    script: Mutex<VecDeque<Turn>>,
    pub requests: Mutex<Vec<GenerationRequest>>,
    caps: ProviderCapabilities,
    fallback: Option<Arc<dyn Fn(usize) -> ModelResponse + Send + Sync>>,
    served: Mutex<usize>,
}

impl ScriptedModel {
    pub fn new(turns: Vec<Turn>) -> Arc<Self> {
        Arc::new(Self {
            id: "scripted:test".into(),
            script: Mutex::new(turns.into()),
            requests: Mutex::new(Vec::new()),
            caps: ProviderCapabilities { can_stream: true, can_tools: true, reports_usage: true, ..Default::default() },
            fallback: None,
            served: Mutex::new(0),
        })
    }

    pub fn responses(rs: Vec<ModelResponse>) -> Arc<Self> {
        Self::new(rs.into_iter().map(Turn::Resp).collect())
    }

    pub fn endless(f: impl Fn(usize) -> ModelResponse + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            id: "scripted:endless".into(),
            script: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            caps: ProviderCapabilities { can_stream: true, can_tools: true, ..Default::default() },
            fallback: Some(Arc::new(f)),
            served: Mutex::new(0),
        })
    }

    pub fn native_schema(turns: Vec<ModelResponse>) -> Arc<Self> {
        let mut m = Arc::try_unwrap(Self::new(turns.into_iter().map(Turn::Resp).collect())).ok().expect("unique");
        m.caps.can_structured_output = true;
        Arc::new(m)
    }

    pub fn request_count(&self) -> usize {
        self.requests.lock().len()
    }

    fn next(&self, req: GenerationRequest) -> Turn {
        self.requests.lock().push(req);
        let n = {
            let mut s = self.served.lock();
            *s += 1;
            *s
        };
        if let Some(t) = self.script.lock().pop_front() {
            return t;
        }
        match &self.fallback {
            Some(f) => Turn::Resp(f(n)),
            None => Turn::Err(NexuraError::Other("scripted model exhausted".into())),
        }
    }
}

fn deltas_of(r: &ModelResponse) -> Vec<StreamDelta> {
    let mut d = Vec::new();
    if let Some(t) = &r.message.content {
        for chunk in t.as_bytes().chunks(4) {
            d.push(StreamDelta::TextDelta { text: String::from_utf8_lossy(chunk).into_owned() });
        }
    }
    for (i, tc) in r.message.tool_calls.iter().enumerate() {
        let args = tc.arguments_string();
        let mid = args.len() / 2;
        d.push(StreamDelta::ToolCallDelta { index: i, id: Some(tc.id.clone()), name: Some(tc.name.clone()), arguments_delta: Some(args[..mid].to_string()) });
        d.push(StreamDelta::ToolCallDelta { index: i, id: None, name: None, arguments_delta: Some(args[mid..].to_string()) });
    }
    if let Some(u) = &r.usage {
        d.push(StreamDelta::Usage { usage: u.clone() });
    }
    d.push(StreamDelta::Finish { reason: r.finish_reason.clone(), response_id: None, response_model: None });
    d
}

#[async_trait]
impl ChatModel for ScriptedModel {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn capabilities(&self) -> ProviderCapabilities {
        self.caps
    }
    async fn generate(&self, request: GenerationRequest, _ctx: &ExecutionContext) -> Result<ModelResponse> {
        match self.next(request) {
            Turn::Resp(r) => Ok(r),
            Turn::Stream(d) => collect_stream(Box::pin(futures::stream::iter(d.into_iter().map(Ok)))).await,
            Turn::Err(e) => Err(e),
            Turn::Hang => futures::future::pending().await,
        }
    }
    async fn stream(&self, request: GenerationRequest, _ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        match self.next(request) {
            Turn::Resp(r) => Ok(Box::pin(futures::stream::iter(deltas_of(&r).into_iter().map(Ok)))),
            Turn::Stream(d) => Ok(Box::pin(futures::stream::iter(d.into_iter().map(Ok)))),
            Turn::Err(e) => Err(e),
            Turn::Hang => Ok(Box::pin(futures::stream::pending())),
        }
    }
}

pub fn text(s: &str) -> ModelResponse {
    ModelResponse::text(s)
}

pub fn text_usage(s: &str, p: u64, c: u64) -> ModelResponse {
    let mut r = ModelResponse::text(s);
    r.usage = Some(Usage::new(p, c));
    r
}

pub fn calls(cs: Vec<(&str, &str, Value)>) -> ModelResponse {
    let tcs = cs.into_iter().map(|(id, name, args)| ToolCall::new(id, name, args)).collect();
    ModelResponse {
        message: Message::assistant_tool_calls(None, tcs),
        usage: None,
        finish_reason: Some("tool_calls".into()),
        response_id: None,
        response_model: None,
    }
}

pub fn call(id: &str, name: &str, args: Value) -> ModelResponse {
    calls(vec![(id, name, args)])
}

pub fn with_usage(mut r: ModelResponse, p: u64, c: u64) -> ModelResponse {
    r.usage = Some(Usage::new(p, c));
    r
}

/// A pure tool that returns `value` as text.
pub fn pure_tool(name: &str, answer: &'static str) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(ToolSpec::new(name, "test tool", json!({"type":"object","properties":{"x":{"type":"integer"}}})), move |_, _| async move {
            Ok(ToolOutput::text(answer))
        })
        .with_effect(ToolEffect::Pure),
    )
}

pub fn kinds(r: &RunResult) -> Vec<RunEventType> {
    r.events.iter().map(|e| e.kind).collect()
}

pub fn event_kinds(events: &[RunEvent]) -> Vec<RunEventType> {
    events.iter().map(|e| e.kind).collect()
}

pub async fn sleep_ms(ms: u64) {
    tokio::time::sleep(Duration::from_millis(ms)).await;
}

/// A memory store that counts searches (to prove recall happens once per run).
pub struct CountingMemory {
    pub inner: nexura_agents::InMemoryMemoryStore,
    pub searches: std::sync::atomic::AtomicUsize,
}

impl CountingMemory {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { inner: Default::default(), searches: Default::default() })
    }
    pub fn searches(&self) -> usize {
        self.searches.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait]
impl nexura_agents::MemoryStore for CountingMemory {
    async fn add(&self, scope: &nexura_agents::MemoryScope, text: &str, metadata: serde_json::Map<String, Value>, expires_at: Option<f64>) -> Result<nexura_agents::MemoryRecord> {
        self.inner.add(scope, text, metadata, expires_at).await
    }
    async fn search(&self, scope: &nexura_agents::MemoryScope, query: &str, limit: usize, min_score: Option<f64>) -> Result<nexura_agents::memory::MemorySearch> {
        self.searches.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.search(scope, query, limit, min_score).await
    }
    async fn delete(&self, scope: &nexura_agents::MemoryScope, id: &str) -> Result<bool> {
        self.inner.delete(scope, id).await
    }
    async fn list(&self, scope: &nexura_agents::MemoryScope, limit: usize) -> Result<Vec<nexura_agents::MemoryRecord>> {
        self.inner.list(scope, limit).await
    }
    async fn prune(&self, scope: Option<&nexura_agents::MemoryScope>) -> Result<usize> {
        self.inner.prune(scope).await
    }
}

/// The first system message of a request.
pub fn system_text(req: &GenerationRequest) -> String {
    req.messages.iter().find(|m| m.role == nexura_core::Role::System).map(|m| m.text().to_string()).unwrap_or_default()
}
