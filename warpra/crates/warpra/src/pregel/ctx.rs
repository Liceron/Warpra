//! Per-run shared state and the [`NodeCtx`] handed to every node.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Map, Value};
use tokio::task::AbortHandle;

use super::algo::{interrupt_id, TaskPath};
use super::cache::Cache;
use super::runtime::{ExecutionInfo, Runtime};
use super::timeout::Progress;
use crate::channels::ChannelMap;
use crate::checkpoint::{CheckpointConfig, CheckpointSaver, PendingWrite};
use crate::error::{GraphBubbleUp, GraphError, NodeError};
use crate::store::BaseStore;
use crate::stream::{StreamSink, StreamWriter};
use crate::types::{consts, Durability, Interrupt, RunConfig, StreamMode};

/// Deferred `put_writes` call of `Durability::Exit`: `(task_id, task_path, writes)`.
pub(crate) type ExitWrite = (String, String, Vec<(String, Value)>);

/// Anonymous resume value (`Command(resume=v)`), consumed by the first `interrupt()` that asks.
/// Nested runs chain to their parent's.
#[derive(Default)]
pub(crate) struct NullResume {
    value: Mutex<Option<Value>>,
    parent: Option<Arc<NullResume>>,
}

impl NullResume {
    pub(crate) fn new(parent: Option<Arc<NullResume>>) -> Self {
        NullResume { value: Mutex::new(None), parent }
    }
    pub(crate) fn set(&self, v: Option<Value>) {
        *self.value.lock() = v;
    }
    pub(crate) fn take(&self) -> Option<Value> {
        if let Some(v) = self.value.lock().take() {
            return Some(v);
        }
        self.parent.as_ref().and_then(|p| p.take())
    }
}

/// Per-task counters and resume state.
pub(crate) struct Scratchpad {
    pub stop: i64,
    pub call_counter: AtomicUsize,
    pub interrupt_counter: AtomicUsize,
    pub subgraph_counter: AtomicUsize,
    pub resume: Mutex<Vec<Value>>,
    pub null_resume: Arc<NullResume>,
}

impl Scratchpad {
    pub(crate) fn new(stop: i64, resume: Vec<Value>, null_resume: Arc<NullResume>) -> Self {
        Scratchpad {
            stop,
            call_counter: AtomicUsize::new(0),
            interrupt_counter: AtomicUsize::new(0),
            subgraph_counter: AtomicUsize::new(0),
            resume: Mutex::new(resume),
            null_resume,
        }
    }
}

/// FIFO chain of background persistence operations (`Durability::Async`): checkpoints and task
/// writes are saved one after the other, off the superstep's critical path, and joined before the
/// run returns. A failed operation fails every later one and surfaces from [`PersistChain::join`].
#[derive(Default)]
pub(crate) struct PersistChain {
    tail: Mutex<Option<tokio::task::JoinHandle<Result<(), GraphError>>>>,
}

impl PersistChain {
    /// Append `op`; it starts once every earlier operation finished successfully.
    pub(crate) fn push<F>(&self, op: F)
    where
        F: std::future::Future<Output = Result<(), GraphError>> + Send + 'static,
    {
        let mut tail = self.tail.lock();
        let prev = tail.take();
        *tail = Some(tokio::spawn(async move {
            if let Some(p) = prev {
                match p.await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => return Err(e),
                    Err(_) => return Err(GraphError::Checkpoint("background persist task was aborted".into())),
                }
            }
            op.await
        }));
    }

    /// Wait for every queued operation; returns the first failure.
    pub(crate) async fn join(&self) -> Result<(), GraphError> {
        let tail = self.tail.lock().take();
        match tail {
            None => Ok(()),
            Some(h) => h.await.unwrap_or_else(|_| Err(GraphError::Checkpoint("background persist task was aborted".into()))),
        }
    }
}

/// State shared by the loop, its tasks and nested calls.
pub(crate) struct RunShared {
    pub saver: Option<Arc<dyn CheckpointSaver>>,
    pub ckpt_cfg: Mutex<CheckpointConfig>,
    pub pending: Mutex<Vec<PendingWrite>>,
    pub durability: Durability,
    pub sink: StreamSink,
    pub null_resume: Arc<NullResume>,
    pub resume_map: Option<Arc<BTreeMap<String, Value>>>,
    pub specs: Arc<ChannelMap>,
    pub store: Option<Arc<dyn BaseStore>>,
    pub cache: Option<Arc<dyn Cache>>,
    pub seen_messages: Mutex<HashSet<String>>,
    pub call_aborts: Mutex<Vec<AbortHandle>>,
    pub exit_writes: Mutex<Vec<ExitWrite>>,
    pub checkpoint_id: Mutex<String>,
    pub resuming: std::sync::atomic::AtomicBool,
    pub retry: Vec<crate::types::RetryPolicy>,
    /// Progress clock of the enclosing task when this is a nested run (idle timeouts).
    pub parent_progress: Option<Arc<Progress>>,
    /// Background persistence queue of `Durability::Async`.
    pub chain: PersistChain,
    /// Replay state handed to subgraphs while this run time-travels.
    pub replay: Mutex<Option<Arc<super::replay::ReplayState>>>,
}

impl RunShared {
    /// Prepare writes before they are applied and persisted: assign message ids, etc.
    pub(crate) fn prepare_writes(&self, writes: &mut [(String, Value)]) {
        for (c, v) in writes.iter_mut() {
            if let Some(spec) = self.specs.get(c) {
                spec.prepare_write(v);
            }
        }
    }

    pub(crate) fn pending_snapshot(&self) -> Vec<PendingWrite> {
        self.pending.lock().clone()
    }

    /// Record and persist the writes of a task (spec 1.9 `put_writes`).
    pub(crate) async fn put_writes(&self, task_id: &str, task_path: &str, writes: Vec<(String, Value)>) -> Result<(), GraphError> {
        if writes.is_empty() {
            return Ok(());
        }
        let mut ws: Vec<(String, Value)> = writes.into_iter().filter(|(c, _)| !self.specs.get(c).is_some_and(|s| s.is_untracked())).collect();
        if ws.is_empty() {
            return Ok(());
        }
        if crate::checkpoint::all_special(&ws) {
            // dedupe by channel keeping the last
            let mut seen = HashSet::new();
            let mut kept: Vec<(String, Value)> = Vec::new();
            for (c, v) in ws.into_iter().rev() {
                if seen.insert(c.clone()) {
                    kept.push((c, v));
                }
            }
            kept.reverse();
            ws = kept;
        }
        let to_save: Vec<(String, Value)>;
        {
            let mut p = self.pending.lock();
            if task_id == consts::NULL_TASK_ID {
                p.retain(|(t, c, _)| !(t == consts::NULL_TASK_ID && consts::writes_idx(c).is_some()));
                let mut sorted = ws.clone();
                sorted.sort_by_key(|(c, _)| consts::writes_idx(c).is_some());
                let mut save: Vec<(String, Value)> = p.iter().filter(|(t, _, _)| t == consts::NULL_TASK_ID).map(|(_, c, v)| (c.clone(), v.clone())).collect();
                save.extend(sorted.iter().cloned());
                p.extend(sorted.into_iter().map(|(c, v)| (task_id.to_string(), c, v)));
                to_save = save;
            } else {
                p.retain(|(t, _, _)| t != task_id);
                p.extend(ws.iter().cloned().map(|(c, v)| (task_id.to_string(), c, v)));
                to_save = ws;
            }
        }
        if let Some(saver) = &self.saver {
            match self.durability {
                Durability::Exit => self.exit_writes.lock().push((task_id.to_string(), task_path.to_string(), to_save)),
                Durability::Async => {
                    let cfg = self.ckpt_cfg.lock().clone();
                    let (saver, task_id, task_path) = (saver.clone(), task_id.to_string(), task_path.to_string());
                    self.chain.push(async move { saver.put_writes(&cfg, &to_save, &task_id, &task_path).await.map_err(GraphError::from) });
                }
                Durability::Sync => {
                    let cfg = self.ckpt_cfg.lock().clone();
                    saver.put_writes(&cfg, &to_save, task_id, task_path).await?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn abort_calls(&self) {
        for h in self.call_aborts.lock().drain(..) {
            h.abort();
        }
    }
}

/// Build the scratchpad of a task: its saved resume list (+ resume map entry) and the shared null resume.
pub(crate) fn scratchpad_for(shared: &RunShared, task_id: &str, ns: &str, stop: i64) -> Arc<Scratchpad> {
    let mut resume: Vec<Value> = Vec::new();
    {
        let pending = shared.pending.lock();
        if let Some((_, _, v)) = pending.iter().find(|(t, c, _)| t == task_id && c == consts::RESUME) {
            resume = match v {
                Value::Array(a) => a.clone(),
                other => vec![other.clone()],
            };
        }
        if let Some(map) = &shared.resume_map {
            if !pending.is_empty() {
                let next_id = interrupt_id(ns, resume.len());
                let first_id = interrupt_id(ns, 0);
                if let Some(v) = map.get(&next_id) {
                    resume.push(v.clone());
                } else if let Some(v) = map.get(&first_id) {
                    resume.push(v.clone());
                }
            }
        }
    }
    Arc::new(Scratchpad::new(stop, resume, shared.null_resume.clone()))
}

pub(crate) struct CtxInner {
    pub config: RunConfig,
    pub task_id: String,
    pub node: String,
    pub step: i64,
    pub ns: String,
    pub path: TaskPath,
    pub scratchpad: Arc<Scratchpad>,
    pub shared: Arc<RunShared>,
    pub snapshot: Arc<ChannelMap>,
    pub writes: Mutex<Vec<(String, Value)>>,
    pub metadata: Map<String, Value>,
    pub tags: Vec<String>,
    pub retrying: std::sync::atomic::AtomicBool,
    pub checkpoint_id: String,
    pub attempt: u32,
    pub first_attempt_time: f64,
    /// Progress clock: this attempt's own (when the node has a timeout) or the enclosing task's.
    pub progress: Option<Arc<Progress>>,
    pub node_error: Option<NodeFailure>,
}

impl CtxInner {
    /// A fresh context for one attempt of the same task: own write buffer, the given attempt number
    /// and progress clock. Contexts of earlier attempts keep their (closed) clock, so stale
    /// background work of a timed-out attempt cannot write into the new one.
    pub(crate) fn attempt_ctx(&self, attempt: u32, progress: Option<Arc<Progress>>, retrying: bool) -> NodeCtx {
        NodeCtx {
            inner: Arc::new(CtxInner {
                config: self.config.clone(),
                task_id: self.task_id.clone(),
                node: self.node.clone(),
                step: self.step,
                ns: self.ns.clone(),
                path: self.path.clone(),
                scratchpad: self.scratchpad.clone(),
                shared: self.shared.clone(),
                snapshot: self.snapshot.clone(),
                writes: Mutex::new(Vec::new()),
                metadata: self.metadata.clone(),
                tags: self.tags.clone(),
                retrying: std::sync::atomic::AtomicBool::new(retrying),
                checkpoint_id: self.checkpoint_id.clone(),
                attempt,
                first_attempt_time: self.first_attempt_time,
                progress,
                node_error: self.node_error.clone(),
            }),
        }
    }
}

/// Failure context passed to a node-level error handler.
#[derive(Clone)]
pub struct NodeFailure {
    /// Name of the node whose execution failed.
    pub node: String,
    /// The error the node ended with (after retries). When the handler runs after a resume it is
    /// rebuilt from the persisted error (kind and message).
    pub error: Arc<NodeError>,
}

impl std::fmt::Debug for NodeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeFailure").field("node", &self.node).field("error", &self.error.to_string()).finish()
    }
}

/// Context passed to every node: config, store, stream writer, `interrupt()` and (functional API) `call`.
#[derive(Clone)]
pub struct NodeCtx {
    pub(crate) inner: Arc<CtxInner>,
}

impl NodeCtx {
    /// Run configuration of this task (`checkpoint_ns` is the task's namespace).
    pub fn config(&self) -> &RunConfig {
        &self.inner.config
    }
    /// Id of the running task.
    pub fn task_id(&self) -> &str {
        &self.inner.task_id
    }
    /// Name of the running node.
    pub fn node_name(&self) -> &str {
        &self.inner.node
    }
    /// Task checkpoint namespace (`parent|node:task_id`).
    pub fn checkpoint_ns(&self) -> &str {
        &self.inner.ns
    }
    /// Current superstep.
    pub fn step(&self) -> i64 {
        self.inner.step
    }
    /// `RemainingSteps` managed value: `stop - step`.
    pub fn remaining_steps(&self) -> i64 {
        self.inner.scratchpad.stop - self.inner.step
    }
    /// `IsLastStep` managed value.
    pub fn is_last_step(&self) -> bool {
        self.inner.step == self.inner.scratchpad.stop - 1
    }
    /// Whether this task is being re-run as part of a resume.
    pub fn is_resuming(&self) -> bool {
        self.inner.shared.resuming.load(Ordering::SeqCst) || self.inner.retrying.load(Ordering::SeqCst)
    }
    /// Long-term store, when the graph was compiled with one.
    pub fn store(&self) -> Option<Arc<dyn BaseStore>> {
        self.inner.shared.store.clone()
    }
    /// Writer for `custom` stream events.
    pub fn writer(&self) -> StreamWriter {
        StreamWriter::new(self.inner.shared.sink.clone()).with_progress(self.inner.progress.clone())
    }
    /// Task metadata (`langgraph_node`, `langgraph_step`, ...).
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.inner.metadata
    }
    /// Snapshot of every state channel at the start of the step (`READ_STATE`).
    pub fn read_state(&self) -> Value {
        let mut m = Map::new();
        for (k, c) in self.inner.snapshot.iter() {
            if k.starts_with("branch:to:") || k.starts_with("join:") || k == consts::TASKS || k == crate::types::START {
                continue;
            }
            if let Some(v) = c.get() {
                m.insert(k.clone(), v);
            }
        }
        Value::Object(m)
    }
    /// Value saved by the previous invocation of a functional entrypoint on this thread.
    pub fn previous(&self) -> Option<Value> {
        self.inner.snapshot.get(consts::PREVIOUS).and_then(|c| c.get())
    }

    pub(crate) fn push_write(&self, channel: &str, value: Value) {
        if let Some(p) = &self.inner.progress {
            // writes of a timed-out attempt are dropped; live ones count as progress
            if !p.is_active() {
                return;
            }
            p.touch(false);
        }
        self.inner.writes.lock().push((channel.to_string(), value));
    }

    /// Record a progress signal for the idle timeout (any standard activity of the node).
    pub(crate) fn touch_progress(&self) {
        if let Some(p) = &self.inner.progress {
            p.touch(false);
        }
    }

    /// Whether this attempt may still schedule work / write (false after its timeout fired).
    pub(crate) fn is_active(&self) -> bool {
        self.inner.progress.as_ref().is_none_or(|p| p.is_active())
    }

    /// Record progress for the node's idle timeout (`runtime.heartbeat()`). A no-op when the node
    /// has no idle timeout. The only signal honoured under `RefreshOn::Heartbeat`.
    pub fn heartbeat(&self) {
        if let Some(p) = &self.inner.progress {
            p.touch(true);
        }
    }

    /// Run-scoped context supplied with `RunConfig::with_context` (inherited by subgraphs).
    pub fn context(&self) -> Option<&Value> {
        self.inner.config.context.as_ref()
    }

    /// The failure being handled, when this task is a node-level error handler
    /// (the `error: NodeError` injection of Python handlers).
    pub fn node_error(&self) -> Option<&NodeFailure> {
        self.inner.node_error.as_ref()
    }

    /// Execution info of this task (`runtime.execution_info`).
    pub fn execution_info(&self) -> ExecutionInfo {
        let i = &self.inner;
        ExecutionInfo {
            checkpoint_id: i.checkpoint_id.clone(),
            checkpoint_ns: i.ns.clone(),
            task_id: i.task_id.clone(),
            thread_id: i.config.thread_id.clone(),
            run_id: i.config.run_id.clone(),
            node_attempt: i.attempt,
            node_first_attempt_time: Some(i.first_attempt_time),
        }
    }

    /// The [`Runtime`] of this task: context, store, stream writer, `previous`, execution info,
    /// heartbeat.
    pub fn runtime(&self) -> Runtime {
        let me = self.clone();
        Runtime::new(self.inner.config.context.clone(), self.store(), self.writer(), self.previous(), self.execution_info(), Arc::new(move || me.heartbeat()))
    }

    /// Whether the run requested `mode` (events of other modes are dropped by the sink anyway).
    pub fn wants_stream(&self, mode: StreamMode) -> bool {
        self.inner.shared.sink.wants(mode)
    }

    /// Emit a `tools` stream event (see [`crate::stream::ToolEvent`]); counts as progress.
    pub fn stream_tool_event(&self, payload: Value) {
        if !self.is_active() {
            return;
        }
        self.touch_progress();
        self.inner.shared.sink.emit(StreamMode::Tools, payload);
    }

    /// Ask a human a question. Returns the resume value when this call was already answered
    /// (or an answer was supplied through `Command(resume=...)`); otherwise returns an interrupt
    /// that **must be propagated with `?`** so the run pauses.
    ///
    /// Interrupts are matched by call order within the node; the node is re-executed from the top
    /// on resume, so side effects before `interrupt` must be idempotent.
    #[must_use = "propagate the interrupt with `?`"]
    pub fn interrupt(&self, payload: impl Serialize) -> Result<Value, GraphBubbleUp> {
        let sp = &self.inner.scratchpad;
        let idx = sp.interrupt_counter.fetch_add(1, Ordering::SeqCst);
        {
            let resume = sp.resume.lock();
            if idx < resume.len() {
                let v = resume[idx].clone();
                let upto = Value::Array(resume[..=idx].to_vec());
                drop(resume);
                self.push_write(consts::RESUME, upto);
                return Ok(v);
            }
        }
        if let Some(v) = sp.null_resume.take() {
            let all = {
                let mut resume = sp.resume.lock();
                resume.push(v.clone());
                Value::Array(resume.clone())
            };
            self.push_write(consts::RESUME, all);
            return Ok(v);
        }
        let answered = sp.resume.lock().len();
        let value = serde_json::to_value(payload).unwrap_or(Value::Null);
        Err(GraphBubbleUp::Interrupt(vec![Interrupt::new(value, interrupt_id(&self.inner.ns, answered))]))
    }

    /// Like [`NodeCtx::interrupt`] but deserialises the resume value into `T`.
    pub fn interrupt_as<T: serde::de::DeserializeOwned>(&self, payload: impl Serialize) -> Result<T, crate::error::NodeError> {
        let v = self.interrupt(payload)?;
        serde_json::from_value(v).map_err(|e| crate::error::NodeError::Validation(format!("invalid resume value: {e}")))
    }

    /// Emit a message (or token chunk) on the `messages` stream with this task's metadata.
    /// Messages with an `id` are deduplicated against messages streamed earlier in the run.
    pub fn stream_message(&self, message: Value) {
        let sink = &self.inner.shared.sink;
        if !sink.wants(StreamMode::Messages) || !self.is_active() {
            return;
        }
        self.touch_progress();
        if let Some(id) = message.get("id").and_then(Value::as_str) {
            // chunks (messages carrying `"chunk": true`) are never deduplicated
            if message.get("chunk").and_then(Value::as_bool) != Some(true) && !self.inner.shared.seen_messages.lock().insert(id.to_string()) {
                return;
            }
        }
        let mut md = self.inner.metadata.clone();
        md.insert("tags".into(), json!(self.inner.tags));
        sink.emit_message(message, Value::Object(md));
    }
}
