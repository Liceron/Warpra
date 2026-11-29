//! Streaming: [`StreamEvent`], the event sink and [`StreamWriter`].

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::error::GraphError;
use crate::types::StreamMode;

/// One event of a streamed run. `ns` is the namespace of the emitting graph (`[]` = root,
/// `["node:task_id", ...]` for subgraphs).
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Full state after a superstep.
    Values {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// State restricted to the output channels.
        data: Value,
    },
    /// `{node: update}` after a task commits.
    Updates {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Update payload.
        data: Value,
    },
    /// Checkpoint snapshot emitted at the start of each tick.
    Checkpoints {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Snapshot payload.
        data: Value,
    },
    /// Task start / result.
    Tasks {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Task payload.
        data: Value,
    },
    /// `{step, timestamp, type, payload}` wrapper of checkpoints and tasks.
    Debug {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Debug payload.
        data: Value,
    },
    /// A message (or token chunk) with its task metadata.
    Messages {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Message / chunk JSON.
        message: Value,
        /// Task metadata (`langgraph_node`, `langgraph_step`, ...).
        metadata: Value,
    },
    /// Payload written through a [`StreamWriter`].
    Custom {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Payload.
        data: Value,
    },
    /// Tool-call lifecycle event: `{"event": "tool-started" | "tool-output-delta" | "tool-finished" |
    /// "tool-error", "tool_call_id": ..., ...}` (see [`ToolEvent`]).
    Tools {
        /// Emitting graph namespace.
        ns: Vec<String>,
        /// Event payload (Python's wire shape).
        data: Value,
    },
}

/// Builders for the payloads of the `tools` stream mode (`pregel/_tools.py` `StreamToolCallHandler`).
pub struct ToolEvent;

impl ToolEvent {
    /// `tool-started`: `{"event", "tool_call_id", "tool_name"[, "input"]}`.
    pub fn started(tool_call_id: &str, tool_name: &str, input: Option<Value>) -> Value {
        let mut v = json!({"event": "tool-started", "tool_call_id": tool_call_id, "tool_name": tool_name});
        if let (Some(i), Some(o)) = (input, v.as_object_mut()) {
            o.insert("input".into(), i);
        }
        v
    }
    /// `tool-output-delta`: `{"event", "tool_call_id", "delta"}`.
    pub fn output_delta(tool_call_id: &str, delta: Value) -> Value {
        json!({"event": "tool-output-delta", "tool_call_id": tool_call_id, "delta": delta})
    }
    /// `tool-finished`: `{"event", "tool_call_id", "output"}`.
    pub fn finished(tool_call_id: &str, output: Value) -> Value {
        json!({"event": "tool-finished", "tool_call_id": tool_call_id, "output": output})
    }
    /// `tool-error`: `{"event", "tool_call_id", "message"}`.
    pub fn error(tool_call_id: &str, message: &str) -> Value {
        json!({"event": "tool-error", "tool_call_id": tool_call_id, "message": message})
    }
}

impl StreamEvent {
    /// The mode of this event.
    pub fn mode(&self) -> StreamMode {
        match self {
            StreamEvent::Values { .. } => StreamMode::Values,
            StreamEvent::Updates { .. } => StreamMode::Updates,
            StreamEvent::Checkpoints { .. } => StreamMode::Checkpoints,
            StreamEvent::Tasks { .. } => StreamMode::Tasks,
            StreamEvent::Debug { .. } => StreamMode::Debug,
            StreamEvent::Messages { .. } => StreamMode::Messages,
            StreamEvent::Custom { .. } => StreamMode::Custom,
            StreamEvent::Tools { .. } => StreamMode::Tools,
        }
    }
    /// Namespace of the emitting graph.
    pub fn ns(&self) -> &[String] {
        match self {
            StreamEvent::Values { ns, .. }
            | StreamEvent::Updates { ns, .. }
            | StreamEvent::Checkpoints { ns, .. }
            | StreamEvent::Tasks { ns, .. }
            | StreamEvent::Debug { ns, .. }
            | StreamEvent::Messages { ns, .. }
            | StreamEvent::Custom { ns, .. }
            | StreamEvent::Tools { ns, .. } => ns,
        }
    }
    /// The payload (`[message, metadata]` for messages).
    pub fn data(&self) -> Value {
        match self {
            StreamEvent::Values { data, .. }
            | StreamEvent::Updates { data, .. }
            | StreamEvent::Checkpoints { data, .. }
            | StreamEvent::Tasks { data, .. }
            | StreamEvent::Debug { data, .. }
            | StreamEvent::Custom { data, .. }
            | StreamEvent::Tools { data, .. } => data.clone(),
            StreamEvent::Messages { message, metadata, .. } => json!([message, metadata]),
        }
    }
    pub(crate) fn new(mode: StreamMode, ns: Vec<String>, data: Value) -> StreamEvent {
        match mode {
            StreamMode::Values => StreamEvent::Values { ns, data },
            StreamMode::Updates => StreamEvent::Updates { ns, data },
            StreamMode::Checkpoints => StreamEvent::Checkpoints { ns, data },
            StreamMode::Tasks => StreamEvent::Tasks { ns, data },
            StreamMode::Debug => StreamEvent::Debug { ns, data },
            StreamMode::Custom => StreamEvent::Custom { ns, data },
            StreamMode::Tools => StreamEvent::Tools { ns, data },
            StreamMode::Messages => {
                let (message, metadata) = match data {
                    Value::Array(mut a) if a.len() == 2 => {
                        let m = a.pop().unwrap_or(Value::Null);
                        (a.pop().unwrap_or(Value::Null), m)
                    }
                    other => (other, Value::Null),
                };
                StreamEvent::Messages { ns, message, metadata }
            }
        }
    }
}

/// Destination of events of one run (shared with nested runs).
#[derive(Clone)]
pub struct StreamSink {
    tx: Option<UnboundedSender<Result<StreamEvent, GraphError>>>,
    modes: Arc<BTreeSet<StreamMode>>,
    ns: Vec<String>,
    subgraphs: bool,
    nested: bool,
}

impl StreamSink {
    pub(crate) fn new(tx: Option<UnboundedSender<Result<StreamEvent, GraphError>>>, modes: BTreeSet<StreamMode>, subgraphs: bool) -> Self {
        StreamSink { tx, modes: Arc::new(modes), ns: Vec::new(), subgraphs, nested: false }
    }
    /// A sink that drops everything.
    pub fn null() -> Self {
        StreamSink { tx: None, modes: Arc::new(BTreeSet::new()), ns: Vec::new(), subgraphs: false, nested: false }
    }
    /// Sink for a nested graph whose namespace is `checkpoint_ns`.
    pub(crate) fn child(&self, checkpoint_ns: &str) -> StreamSink {
        StreamSink {
            tx: self.tx.clone(),
            modes: self.modes.clone(),
            ns: checkpoint_ns.split('|').filter(|s| !s.is_empty()).map(String::from).collect(),
            subgraphs: self.subgraphs,
            nested: true,
        }
    }
    /// Whether any consumer wants `mode`.
    pub fn wants(&self, mode: StreamMode) -> bool {
        self.tx.is_some() && self.modes.contains(&mode) && (!self.nested || self.subgraphs || mode == StreamMode::Custom)
    }
    /// Emit an event when wanted.
    pub fn emit(&self, mode: StreamMode, data: Value) {
        if !self.wants(mode) {
            return;
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(Ok(StreamEvent::new(mode, self.ns.clone(), data)));
        }
    }
    /// Emit a message event with metadata.
    pub fn emit_message(&self, message: Value, metadata: Value) {
        self.emit(StreamMode::Messages, json!([message, metadata]));
    }
}

/// Handle given to nodes for emitting `custom` stream payloads. A no-op unless the `custom` mode is requested.
#[derive(Clone)]
pub struct StreamWriter {
    sink: StreamSink,
    progress: Option<Arc<crate::pregel::timeout::Progress>>,
}

impl StreamWriter {
    pub(crate) fn new(sink: StreamSink) -> Self {
        StreamWriter { sink, progress: None }
    }
    pub(crate) fn with_progress(mut self, p: Option<Arc<crate::pregel::timeout::Progress>>) -> Self {
        self.progress = p;
        self
    }
    /// Emit a custom payload. Counts as progress for the node's idle timeout; output of an attempt
    /// that already timed out is dropped.
    pub fn write(&self, value: impl Into<Value>) {
        if let Some(p) = &self.progress {
            if !p.is_active() {
                return;
            }
            p.touch(false);
        }
        self.sink.emit(StreamMode::Custom, value.into());
    }
}
