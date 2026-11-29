//! Functional API: [`Entrypoint`] and `task`s (`@entrypoint` / `@task`).
//!
//! An entrypoint compiles to a one-node [`Pregel`] triggered by `__start__`. Inside it, calls to
//! [`NodeCtx::call`] / [`TaskDef::call`] start *tasks* concurrently and return futures. Task results
//! are written as pending writes of the running checkpoint, so when the entrypoint is re-run after
//! an interrupt or crash, tasks that already finished return their recorded result without
//! executing again. The entrypoint body must therefore call tasks in a deterministic order.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use futures::future::BoxFuture;
use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::task::JoinHandle;

use crate::channels::{Channel, ChannelMap, EphemeralValue, LastValue};
use crate::checkpoint::CheckpointSaver;
use crate::error::{GraphBubbleUp, NodeError};
use crate::graph::draw::{DrawEdge, GraphDef};
use crate::pregel::algo::{read_task_statuses, task_id, task_path_str, xxh3_128_hexdigest, TaskPath};
use crate::pregel::ctx::{scratchpad_for, CtxInner, NodeCtx};
use crate::pregel::node::{ChannelWrite, Node, PregelNode, ReadSet};
use crate::pregel::{Cache, CheckpointerMode, Pregel, PregelInner};
use crate::store::BaseStore;
use crate::error::GraphError;
use crate::pregel::runtime::scope_ctx;
use crate::pregel::timeout::{run_timed, Progress};
use crate::types::{consts, CachePolicy, Keys, NodeOutput, Nodes, RetryPolicy, StreamMode, TimeoutPolicy, END, START};

/// Result of an entrypoint: what the caller receives and what is saved as `previous`.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryResult {
    /// Value returned to the caller.
    pub value: Value,
    /// Value saved for the next invocation on the same thread (`ctx.previous()`).
    pub save: Value,
}

impl EntryResult {
    /// `entrypoint.final(value=..., save=...)`.
    pub fn final_(value: impl Into<Value>, save: impl Into<Value>) -> Self {
        EntryResult { value: value.into(), save: save.into() }
    }
}

impl From<Value> for EntryResult {
    fn from(v: Value) -> Self {
        EntryResult { save: v.clone(), value: v }
    }
}

type EntryFn = Arc<dyn Fn(Value, NodeCtx) -> BoxFuture<'static, Result<EntryResult, NodeError>> + Send + Sync>;

struct EntryNode {
    f: EntryFn,
}

#[async_trait]
impl Node for EntryNode {
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        let r = (self.f)(input, ctx).await?;
        Ok(NodeOutput::Entry(r.value, r.save))
    }
}

/// Builder of a functional-API workflow.
pub struct Entrypoint {
    name: String,
    f: EntryFn,
    checkpointer: CheckpointerMode,
    store: Option<Arc<dyn BaseStore>>,
    cache: Option<Arc<dyn Cache>>,
    retry: Vec<RetryPolicy>,
    cache_policy: Option<CachePolicy>,
    step_timeout: Option<Duration>,
    timeout: Option<TimeoutPolicy>,
}

impl Entrypoint {
    /// `async |input: Value, ctx: NodeCtx| -> Result<impl Into<EntryResult>, NodeError>`.
    pub fn new<F, Fut, O>(name: impl Into<String>, f: F) -> Self
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
        O: Into<EntryResult> + 'static,
    {
        let f: EntryFn = Arc::new(move |v, c| {
            let fut = f(v, c);
            Box::pin(async move { fut.await.map(Into::into) })
        });
        Entrypoint { name: name.into(), f, checkpointer: CheckpointerMode::Inherit, store: None, cache: None, retry: Vec::new(), cache_policy: None, step_timeout: None, timeout: None }
    }
    /// Per-attempt timeout of the workflow (`entrypoint(timeout=...)`). A timeout that is zero,
    /// negative or not finite is rejected.
    pub fn timeout(mut self, t: impl Into<TimeoutPolicy>) -> Result<Self, GraphError> {
        self.timeout = t.into().coerce()?;
        Ok(self)
    }
    /// Use this checkpointer.
    pub fn checkpointer(mut self, s: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = CheckpointerMode::Saver(s);
        self
    }
    /// Attach a store.
    pub fn store(mut self, s: Arc<dyn BaseStore>) -> Self {
        self.store = Some(s);
        self
    }
    /// Attach a node cache backend.
    pub fn cache(mut self, c: Arc<dyn Cache>) -> Self {
        self.cache = Some(c);
        self
    }
    /// Default retry policy for tasks without their own.
    pub fn retry_policy(mut self, p: RetryPolicy) -> Self {
        self.retry.push(p);
        self
    }
    /// Cache policy for the entrypoint itself.
    pub fn cache_policy(mut self, p: CachePolicy) -> Self {
        self.cache_policy = Some(p);
        self
    }
    /// Timeout of the (single) superstep.
    pub fn step_timeout(mut self, d: Duration) -> Self {
        self.step_timeout = Some(d);
        self
    }

    /// Compile into a [`Pregel`] with channels `__start__` (ephemeral), `__end__` and `__previous__`.
    pub fn build(self) -> Pregel {
        let mut channels = ChannelMap::new();
        let mut start: Box<dyn Channel> = Box::new(EphemeralValue::new(true));
        start.set_key(START.into());
        channels.insert(START.into(), start);
        let mut end: Box<dyn Channel> = Box::new(LastValue::new());
        end.set_key(END.into());
        channels.insert(END.into(), end);
        let mut prev: Box<dyn Channel> = Box::new(LastValue::new());
        prev.set_key(consts::PREVIOUS.into());
        channels.insert(consts::PREVIOUS.into(), prev);
        let mut nodes: IndexMap<String, PregelNode> = IndexMap::new();
        nodes.insert(
            self.name.clone(),
            PregelNode {
                name: self.name.clone(),
                triggers: vec![START.into()],
                channels: ReadSet::One(START.into()),
                bound: Arc::new(EntryNode { f: self.f }),
                writers: vec![ChannelWrite::Entry],
                retry_policy: Vec::new(),
                cache_policy: self.cache_policy.clone(),
                tags: Vec::new(),
                metadata: Map::new(),
                timeout: self.timeout,
                error_handler: None,
                is_error_handler: false,
            },
        );
        let mut t2n: HashMap<String, Vec<String>> = HashMap::new();
        t2n.insert(START.into(), vec![self.name.clone()]);
        let graph = GraphDef {
            nodes: vec![self.name.clone()],
            edges: vec![
                DrawEdge { source: START.into(), target: self.name.clone(), conditional: false, label: None },
                DrawEdge { source: self.name.clone(), target: END.into(), conditional: false, label: None },
            ],
        };
        Pregel::from_inner(PregelInner {
            name: self.name,
            nodes,
            channels,
            output: Keys::One(END.into()),
            stream: Keys::One(END.into()),
            interrupt_before: Nodes::None,
            interrupt_after: Nodes::None,
            trigger_to_nodes: t2n,
            checkpointer: self.checkpointer,
            store: self.store,
            cache: self.cache,
            retry_policy: self.retry,
            cache_policy: None,
            step_timeout: self.step_timeout,
            context_validator: None,
            schemas: Default::default(),
            graph,
        })
    }
}

/// Options of a task call.
#[derive(Clone, Default)]
pub struct TaskOpts {
    /// Retry policies (first matching wins); falls back to the graph's.
    pub retry: Vec<RetryPolicy>,
    /// Result cache policy.
    pub cache: Option<CachePolicy>,
    /// Per-attempt timeout of the task (`@task(timeout=...)`).
    pub timeout: Option<TimeoutPolicy>,
}

type TaskFn = Arc<dyn Fn(Value, NodeCtx) -> BoxFuture<'static, Result<Value, NodeError>> + Send + Sync>;

/// A reusable task definition (`@task`).
#[derive(Clone)]
pub struct TaskDef {
    name: String,
    f: TaskFn,
    opts: TaskOpts,
}

impl TaskDef {
    /// Define a task from an async function of `(args, ctx)`.
    pub fn new<F, Fut>(name: impl Into<String>, f: F) -> Self
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
    {
        TaskDef { name: name.into(), f: Arc::new(move |a, c| Box::pin(f(a, c))), opts: TaskOpts::default() }
    }
    /// Add a retry policy.
    pub fn retry(mut self, p: RetryPolicy) -> Self {
        self.opts.retry.push(p);
        self
    }
    /// Set the cache policy.
    pub fn cache(mut self, p: CachePolicy) -> Self {
        self.opts.cache = Some(p);
        self
    }
    /// Per-attempt timeout (a `Duration` is a hard run timeout); invalid policies are rejected.
    pub fn timeout(mut self, t: impl Into<TimeoutPolicy>) -> Result<Self, GraphError> {
        self.opts.timeout = t.into().coerce()?;
        Ok(self)
    }
    /// Schedule the task; the returned future resolves with its result.
    pub fn call(&self, ctx: &NodeCtx, args: Value) -> TaskFuture {
        ctx.call_arc(&self.name, args, self.f.clone(), self.opts.clone())
    }
    /// Clear this task's cache namespace.
    pub async fn clear_cache(&self, cache: &dyn Cache) {
        cache.clear(Some(&["__pregel_ns_writes".to_string(), self.name.clone()])).await;
    }
}

/// Future of a scheduled task.
pub struct TaskFuture {
    state: TaskState,
}

enum TaskState {
    Ready(Option<Result<Value, NodeError>>),
    Running(JoinHandle<Result<Value, NodeError>>),
}

impl Future for TaskFuture {
    type Output = Result<Value, NodeError>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match &mut self.state {
            TaskState::Ready(r) => Poll::Ready(r.take().unwrap_or(Err(NodeError::Cancelled))),
            TaskState::Running(h) => match Pin::new(h).poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(Ok(r)) => Poll::Ready(r),
                Poll::Ready(Err(e)) if e.is_panic() => Poll::Ready(Err(NodeError::Failed("task panicked".into()))),
                Poll::Ready(Err(_)) => Poll::Ready(Err(NodeError::Cancelled)),
            },
        }
    }
}

impl NodeCtx {
    /// Schedule a functional-API task named `name` running `f(args, ctx)`; see the module docs.
    pub fn call<F, Fut>(&self, name: &str, args: Value, f: F) -> TaskFuture
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
    {
        self.call_with(name, args, f, TaskOpts::default())
    }

    /// [`NodeCtx::call`] with retry / cache options.
    pub fn call_with<F, Fut>(&self, name: &str, args: Value, f: F, opts: TaskOpts) -> TaskFuture
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
    {
        self.call_arc(name, args, Arc::new(move |a, c| Box::pin(f(a, c))), opts)
    }

    fn call_arc(&self, name: &str, args: Value, f: TaskFn, opts: TaskOpts) -> TaskFuture {
        if !self.is_active() {
            // the attempt already timed out: no new child work
            return TaskFuture { state: TaskState::Ready(Some(Err(NodeError::Cancelled))) };
        }
        self.touch_progress();
        let inner = &self.inner;
        let shared = inner.shared.clone();
        let write_idx = inner.scratchpad.call_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let checkpoint_ns = format!("{}|{}", inner.ns, name);
        let ckpt_id = shared.checkpoint_id.lock().clone();
        let parent_path = task_path_str(&inner.path);
        let idx_s = write_idx.to_string();
        let id = task_id(&ckpt_id, &checkpoint_ns, inner.step, name, consts::PUSH, &[parent_path.as_str(), idx_s.as_str()]);
        let ns = format!("{checkpoint_ns}{}{id}", consts::NS_END);
        let path = TaskPath::Call { parent: Box::new(inner.path.clone()), idx: write_idx, parent_id: inner.task_id.clone() };

        // already finished in a previous run? return the recorded result without executing
        let statuses = read_task_statuses(&shared.pending_snapshot());
        if let Some(st) = statuses.get(&id) {
            if st.finished() {
                let v = st.output.iter().find(|(c, _)| c == consts::RETURN).map(|(_, v)| v.clone()).unwrap_or(Value::Null);
                return TaskFuture { state: TaskState::Ready(Some(Ok(v))) };
            }
        }

        let name = name.to_string();
        let parent = inner.clone();
        let handle = tokio::spawn(run_call_task(parent, shared.clone(), id, ns, path, name, args, f, opts));
        shared.call_aborts.lock().push(handle.abort_handle());
        TaskFuture { state: TaskState::Running(handle) }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_call_task(
    parent: Arc<CtxInner>,
    shared: Arc<crate::pregel::ctx::RunShared>,
    id: String,
    ns: String,
    path: TaskPath,
    name: String,
    args: Value,
    f: TaskFn,
    opts: TaskOpts,
) -> Result<Value, NodeError> {
    let path_str = task_path_str(&path);
    let sink = shared.sink.clone();
    let payload = json!({"id": id, "name": name, "input": args, "triggers": [consts::PUSH]});
    sink.emit(StreamMode::Tasks, payload);

    // cache
    let cache_key = match (&opts.cache, &shared.cache) {
        (Some(pol), Some(_)) => {
            let bytes = match &pol.key_func {
                Some(kf) => kf(&args),
                None => serde_json::to_vec(&args).unwrap_or_default(),
            };
            Some((vec!["__pregel_ns_writes".to_string(), name.clone()], xxh3_128_hexdigest(&bytes), pol.ttl))
        }
        _ => None,
    };
    if let (Some((cns, key, _)), Some(cache)) = (&cache_key, &shared.cache) {
        if let Some(hit) = cache.get(cns, key).await {
            let value = hit.iter().find(|(c, _)| c == consts::RETURN).map(|(_, v)| v.clone()).unwrap_or(Value::Null);
            shared.put_writes(&id, &path_str, hit).await.map_err(NodeError::from)?;
            sink.emit(StreamMode::Updates, json!({ name.clone(): value, "__metadata__": {"cached": true} }));
            return Ok(value);
        }
    }

    let scratchpad = scratchpad_for(&shared, &id, &ns, parent.scratchpad.stop);
    let mut cfg = parent.config.clone();
    cfg.checkpoint_ns = ns.clone();
    let mut metadata = parent.metadata.clone();
    metadata.insert("langgraph_node".into(), json!(name));
    metadata.insert("langgraph_checkpoint_ns".into(), json!(ns));
    let template = CtxInner {
        config: cfg,
        task_id: id.clone(),
        node: name.clone(),
        step: parent.step,
        ns: ns.clone(),
        path: path.clone(),
        scratchpad: scratchpad.clone(),
        shared: shared.clone(),
        snapshot: parent.snapshot.clone(),
        writes: Mutex::new(Vec::new()),
        metadata,
        tags: parent.tags.clone(),
        retrying: std::sync::atomic::AtomicBool::new(false),
        checkpoint_id: parent.checkpoint_id.clone(),
        attempt: 1,
        first_attempt_time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
        progress: None,
        node_error: None,
    };
    let retry: Vec<RetryPolicy> = if opts.retry.is_empty() { shared.retry.clone() } else { opts.retry.clone() };
    let timeout = opts.timeout.and_then(|t| t.coerce().ok().flatten());
    let mut attempts = 0u32;
    let mut retrying = false;
    loop {
        // own clock when the task has a timeout, otherwise the caller's (progress of a child task is
        // progress of its parent)
        let progress = match &timeout {
            Some(t) => Some(Progress::new(t.refresh_on, parent.progress.clone())),
            None => parent.progress.clone(),
        };
        let ctx = template.attempt_ctx(attempts + 1, progress.clone(), retrying);
        let call = scope_ctx(ctx.clone(), f(args.clone(), ctx.clone()));
        let mut watchdog = false;
        let attempt: Result<Value, NodeError> = match (&timeout, &progress) {
            (Some(pol), Some(pr)) => match run_timed(&name, pol, pr, call).await {
                Ok(r) => r,
                Err(t) => {
                    watchdog = true;
                    Err(NodeError::Timeout(t))
                }
            },
            _ => call.await,
        };
        match attempt {
            Ok(value) => {
                let mut writes: Vec<(String, Value)> = std::mem::take(&mut *ctx.inner.writes.lock());
                writes.push((consts::RETURN.to_string(), value.clone()));
                shared.put_writes(&id, &path_str, writes.clone()).await.map_err(NodeError::from)?;
                if let (Some((cns, key, ttl)), Some(cache)) = (&cache_key, &shared.cache) {
                    cache.set(cns, key, vec![(consts::RETURN.to_string(), value.clone())], *ttl).await;
                }
                sink.emit(StreamMode::Updates, json!({ name.clone(): value }));
                sink.emit(
                    StreamMode::Tasks,
                    json!({"id": id, "name": name, "error": null, "interrupts": [], "result": {consts::RETURN: value}}),
                );
                return Ok(value);
            }
            Err(NodeError::Bubble(GraphBubbleUp::Interrupt(is))) => {
                let resume: Vec<(String, Value)> = std::mem::take(&mut *ctx.inner.writes.lock()).into_iter().filter(|(c, _)| c == consts::RESUME).collect();
                if !is.is_empty() {
                    let mut ws = vec![(consts::INTERRUPT.to_string(), serde_json::to_value(&is).unwrap_or_default())];
                    ws.extend(resume);
                    shared.put_writes(&id, &path_str, ws).await.map_err(NodeError::from)?;
                }
                return Err(NodeError::Bubble(GraphBubbleUp::Interrupt(is)));
            }
            Err(e @ NodeError::Bubble(_)) => return Err(e),
            Err(e) => {
                let give_up = match retry.iter().find(|p| p.matches(&e)) {
                    None => true,
                    Some(pol) => {
                        attempts += 1;
                        attempts >= pol.max_attempts
                    }
                };
                if give_up {
                    let mut ws = vec![(consts::ERROR.to_string(), crate::pregel::loop_::error_payload(&e))];
                    if !watchdog {
                        ws.extend(std::mem::take(&mut *ctx.inner.writes.lock()).into_iter().filter(|(c, _)| c == consts::RESUME));
                    }
                    shared.put_writes(&id, &path_str, ws).await.map_err(NodeError::from)?;
                    return Err(e);
                }
                let pol = retry.iter().find(|p| p.matches(&e)).expect("matched above");
                let mut secs = pol.interval(attempts);
                if pol.jitter {
                    secs += rand::random::<f64>();
                }
                tokio::time::sleep(Duration::from_secs_f64(secs)).await;
                retrying = true;
                scratchpad.interrupt_counter.store(0, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
}
