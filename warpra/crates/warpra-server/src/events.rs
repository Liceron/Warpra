//! Engine stream events -> SSE events (spec 7.10): the SDK stream modes, `messages` accumulation
//! (`messages/metadata|partial|complete`), subgraph namespaces and error type names.

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;
use warpra::{GraphError, NodeError, StreamEvent, StreamMode};
use serde_json::{json, Map, Value};

use crate::error::ApiError;
use crate::sse::{namespaced, SseEvent};
use crate::wire::{message_to_wire, values_to_wire, WireMessages};

/// Every stream mode the server accepts (spec 7.10.1).
pub const SUPPORTED_MODES: [&str; 9] = ["values", "updates", "messages", "messages-tuple", "custom", "checkpoints", "tasks", "debug", "tools"];

/// The client modes of a run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModeSet {
    /// `values`.
    pub values: bool,
    /// `updates`.
    pub updates: bool,
    /// `messages` (accumulated).
    pub messages: bool,
    /// `messages-tuple`.
    pub messages_tuple: bool,
    /// `custom`.
    pub custom: bool,
    /// `checkpoints`.
    pub checkpoints: bool,
    /// `tasks`.
    pub tasks: bool,
    /// `debug`.
    pub debug: bool,
    /// `tools`.
    pub tools: bool,
}

impl ModeSet {
    /// Validate client modes (422 `unsupported_stream_mode`, `param: stream_mode`).
    pub fn parse(modes: &[String]) -> Result<Self, ApiError> {
        let mut m = ModeSet::default();
        for s in modes {
            match s.as_str() {
                "values" => m.values = true,
                "updates" => m.updates = true,
                "messages" => m.messages = true,
                "messages-tuple" => m.messages_tuple = true,
                "custom" => m.custom = true,
                "checkpoints" => m.checkpoints = true,
                "tasks" => m.tasks = true,
                "debug" => m.debug = true,
                "tools" => m.tools = true,
                other => {
                    return Err(ApiError::unprocessable("unsupported_stream_mode", format!("stream mode '{other}' is not supported (supported: {})", SUPPORTED_MODES.join(", ")))
                        .with_param("stream_mode"))
                }
            }
        }
        Ok(m)
    }

    /// Engine modes for these client modes, plus `values` (final output) and `updates` (task ends of
    /// accumulated messages); `checkpoints` also when thread subscribers want `state_update`.
    pub fn engine_modes(&self, state_updates: bool) -> Vec<StreamMode> {
        let mut v = vec![StreamMode::Values];
        if self.updates || self.messages {
            v.push(StreamMode::Updates);
        }
        if self.messages || self.messages_tuple {
            v.push(StreamMode::Messages);
        }
        if self.custom {
            v.push(StreamMode::Custom);
        }
        if self.checkpoints || state_updates {
            v.push(StreamMode::Checkpoints);
        }
        if self.tasks {
            v.push(StreamMode::Tasks);
        }
        if self.debug {
            v.push(StreamMode::Debug);
        }
        if self.tools {
            v.push(StreamMode::Tools);
        }
        v
    }

    /// Whether an SSE event name (without `|ns`) belongs to these modes (join stream filters).
    pub fn wants_event(&self, name: &str) -> bool {
        let base = name.split('|').next().unwrap_or(name);
        match base {
            "values" => self.values,
            "updates" => self.updates,
            "messages" => self.messages_tuple,
            "messages/metadata" | "messages/partial" | "messages/complete" => self.messages,
            "custom" => self.custom,
            "checkpoints" => self.checkpoints,
            "tasks" => self.tasks,
            "debug" => self.debug,
            "tools" => self.tools,
            _ => true,
        }
    }
}

/// Remove `__pregel_*` keys at any depth.
pub fn strip_pregel(v: &Value) -> Value {
    match v {
        Value::Object(o) => Value::Object(o.iter().filter(|(k, _)| !k.starts_with("__pregel_")).map(|(k, x)| (k.clone(), strip_pregel(x))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(strip_pregel).collect()),
        other => other.clone(),
    }
}

/// `(error type, message)` of an engine error (spec 7.10.3).
pub fn error_kind(e: &GraphError) -> (String, String) {
    let ty = match e {
        GraphError::Recursion { .. } => "GraphRecursionError".to_string(),
        GraphError::InvalidUpdate(_) => "InvalidUpdateError".into(),
        GraphError::EmptyInput(_) => "EmptyInputError".into(),
        GraphError::EmptyChannel(_) => "EmptyChannelError".into(),
        GraphError::Validation(_) | GraphError::Config(_) => "ValidationError".into(),
        GraphError::Node { source, .. } => node_error_kind(source),
        GraphError::Timeout => "TimeoutError".into(),
        GraphError::Cancelled => "RunCancelled".into(),
        GraphError::Resume(_) => "InvalidUpdateError".into(),
        GraphError::UnknownInterrupt { .. } => "UnknownInterruptError".into(),
        GraphError::ParentCommand(_) | GraphError::Interrupted(_) => "GraphBubbleUp".into(),
        GraphError::Checkpoint(_) | GraphError::Store(_) => "InternalError".into(),
    };
    (ty, e.to_string())
}

fn node_error_kind(e: &NodeError) -> String {
    match e {
        NodeError::Graph(g) => error_kind(g).0,
        NodeError::Validation(_) => "ValidationError".into(),
        NodeError::Timeout(_) => "TimeoutError".into(),
        NodeError::Cancelled => "RunCancelled".into(),
        _ => "NodeError".into(),
    }
}

/// Merge a message chunk into the accumulated message (spec 7.10.2 step 3).
fn merge_chunk(acc: Option<&Value>, chunk: &Value) -> Value {
    let mut out: Map<String, Value> = acc.and_then(Value::as_object).cloned().unwrap_or_default();
    let Some(c) = chunk.as_object() else { return chunk.clone() };
    for (k, v) in c {
        match k.as_str() {
            "content" => {
                let prev = out.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                match v {
                    Value::String(s) => {
                        out.insert("content".into(), Value::String(prev + s));
                    }
                    Value::Null => {}
                    other => {
                        out.insert("content".into(), other.clone());
                    }
                }
            }
            "tool_calls" => {
                let mut calls: Vec<Value> = out.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                for (pos, tc) in v.as_array().cloned().unwrap_or_default().into_iter().enumerate() {
                    let idx = tc.get("index").and_then(Value::as_u64).map(|i| i as usize).unwrap_or(pos);
                    while calls.len() <= idx {
                        calls.push(json!({"id": null, "name": null, "arguments": ""}));
                    }
                    let slot = calls[idx].as_object_mut().expect("tool call slot is an object");
                    for (tk, tv) in tc.as_object().cloned().unwrap_or_default() {
                        match tk.as_str() {
                            "arguments" => {
                                let prev = slot.get("arguments").and_then(Value::as_str).unwrap_or("").to_string();
                                let add = match &tv {
                                    Value::String(s) => s.clone(),
                                    Value::Null => String::new(),
                                    other => other.to_string(),
                                };
                                slot.insert("arguments".into(), Value::String(prev + &add));
                            }
                            "index" => {}
                            _ if tv.is_null() => {}
                            _ => {
                                slot.insert(tk, tv);
                            }
                        }
                    }
                }
                out.insert("tool_calls".into(), Value::Array(calls));
            }
            "chunk" => {}
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

/// An accumulated message as a complete message: no chunk flag, tool-call arguments parsed when they
/// are complete JSON.
fn finalize(m: &Value) -> Value {
    let mut m = m.clone();
    if let Some(o) = m.as_object_mut() {
        o.remove("chunk");
        if let Some(calls) = o.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for c in calls {
                if let Some(args) = c.get("arguments").and_then(Value::as_str).map(String::from) {
                    let parsed = if args.trim().is_empty() { json!({}) } else { serde_json::from_str(&args).unwrap_or(Value::String(args)) };
                    c["arguments"] = parsed;
                }
            }
        }
    }
    m
}

struct Acc {
    message: Value,
    node: String,
    ns: Vec<String>,
}

/// Maps the engine events of one run to SSE events.
pub struct EventMapper {
    modes: ModeSet,
    subgraphs: bool,
    message_keys: Vec<String>,
    wire: WireMessages,
    run_id: String,
    acc: IndexMap<String, Acc>,
    seen: HashSet<String>,
    open_chunks: HashMap<String, String>,
    k: u64,
    /// Data of the last root `values` event (wire-converted), the run output (spec 7.1 step 6).
    pub last_values: Option<Value>,
    /// Root checkpoints seen (`(config, values, next)`) for thread `state_update` events.
    pub root_checkpoints: Vec<Value>,
}

impl EventMapper {
    /// A mapper for one run.
    pub fn new(modes: ModeSet, subgraphs: bool, message_keys: Vec<String>, wire: WireMessages, run_id: impl Into<String>) -> Self {
        EventMapper {
            modes,
            subgraphs,
            message_keys,
            wire,
            run_id: run_id.into(),
            acc: IndexMap::new(),
            seen: HashSet::new(),
            open_chunks: HashMap::new(),
            k: 0,
            last_values: None,
            root_checkpoints: Vec::new(),
        }
    }

    fn name(&self, base: &str, ns: &[String]) -> String {
        if self.subgraphs {
            namespaced(base, ns)
        } else {
            base.to_string()
        }
    }

    fn values(&self, v: &Value) -> Value {
        values_to_wire(v, &self.message_keys, self.wire)
    }

    fn message(&self, m: &Value) -> Value {
        match self.wire {
            WireMessages::LangChain => message_to_wire(m),
            WireMessages::Native => m.clone(),
        }
    }

    fn updates(&self, v: &Value) -> Value {
        match v.as_object() {
            Some(o) => Value::Object(o.iter().map(|(k, u)| (k.clone(), if k == "__interrupt__" { u.clone() } else { self.values(u) })).collect()),
            None => v.clone(),
        }
    }

    fn checkpoint_payload(&self, p: &Value) -> Value {
        let mut p = strip_pregel(p);
        if let Some(v) = p.get("values").cloned() {
            p["values"] = self.values(&v);
        }
        p
    }

    /// SSE events of one engine event (possibly several for `messages`).
    pub fn map(&mut self, ev: &StreamEvent) -> Vec<SseEvent> {
        let ns = ev.ns().to_vec();
        let mut out = Vec::new();
        match ev {
            StreamEvent::Values { data, .. } => {
                let v = self.values(data);
                if ns.is_empty() {
                    self.last_values = Some(v.clone());
                }
                if self.modes.values {
                    out.push(SseEvent::new(self.name("values", &ns), v));
                }
            }
            StreamEvent::Updates { data, .. } => {
                if self.modes.messages {
                    if let Some(o) = data.as_object() {
                        let nodes: Vec<String> = o.keys().cloned().collect();
                        for n in nodes {
                            out.extend(self.task_done(&n, &ns));
                        }
                    }
                }
                if self.modes.updates {
                    out.push(SseEvent::new(self.name("updates", &ns), self.updates(data)));
                }
            }
            StreamEvent::Checkpoints { data, .. } => {
                let p = self.checkpoint_payload(data);
                if ns.is_empty() {
                    self.root_checkpoints.push(p.clone());
                }
                if self.modes.checkpoints {
                    out.push(SseEvent::new(self.name("checkpoints", &ns), p));
                }
            }
            StreamEvent::Tasks { data, .. } => {
                if self.modes.tasks {
                    out.push(SseEvent::new(self.name("tasks", &ns), strip_pregel(data)));
                }
            }
            StreamEvent::Debug { data, .. } => {
                if self.modes.debug {
                    let mut d = strip_pregel(data);
                    if d.get("type").and_then(Value::as_str) == Some("checkpoint") {
                        if let Some(p) = d.get("payload").cloned() {
                            d["payload"] = self.checkpoint_payload(&p);
                        }
                    }
                    out.push(SseEvent::new(self.name("debug", &ns), d));
                }
            }
            StreamEvent::Custom { data, .. } => {
                if self.modes.custom {
                    out.push(SseEvent::new(self.name("custom", &ns), data.clone()));
                }
            }
            StreamEvent::Tools { data, .. } => {
                if self.modes.tools {
                    out.push(SseEvent::new(self.name("tools", &ns), data.clone()));
                }
            }
            StreamEvent::Messages { message, metadata, .. } => {
                if self.modes.messages_tuple {
                    out.push(SseEvent::new(self.name("messages", &ns), json!([self.message(message), metadata])));
                }
                if self.modes.messages {
                    out.extend(self.accumulate(message, metadata, &ns));
                }
            }
        }
        out
    }

    fn accumulate(&mut self, m: &Value, md: &Value, ns: &[String]) -> Vec<SseEvent> {
        let chunk = m.get("chunk").and_then(Value::as_bool).unwrap_or(false);
        let node = md.get("langgraph_node").and_then(Value::as_str).unwrap_or("").to_string();
        let task_key = format!("{}#{}", md.get("langgraph_checkpoint_ns").and_then(Value::as_str).unwrap_or(""), node);
        let id = match m.get("id").and_then(Value::as_str) {
            Some(id) => id.to_string(),
            None if chunk => match self.open_chunks.get(&task_key) {
                Some(id) => id.clone(),
                None => {
                    self.k += 1;
                    let id = format!("msg-{}-{}", self.run_id, self.k);
                    self.open_chunks.insert(task_key.clone(), id.clone());
                    id
                }
            },
            None => {
                self.k += 1;
                format!("msg-{}-{}", self.run_id, self.k)
            }
        };
        if !chunk {
            self.open_chunks.remove(&task_key);
        }
        let mut out = Vec::new();
        if self.seen.insert(id.clone()) {
            let mut o = Map::new();
            o.insert(id.clone(), json!({"metadata": md}));
            out.push(SseEvent::new(self.name("messages/metadata", ns), Value::Object(o)));
        }
        let mut m = m.clone();
        if let Some(o) = m.as_object_mut() {
            o.insert("id".into(), Value::String(id.clone()));
        }
        if chunk {
            let merged = merge_chunk(self.acc.get(&id).map(|a| &a.message), &m);
            self.acc.insert(id.clone(), Acc { message: merged.clone(), node, ns: ns.to_vec() });
            out.push(SseEvent::new(self.name("messages/partial", ns), json!([self.message(&finalize(&merged))])));
        } else {
            self.acc.shift_remove(&id);
            out.push(SseEvent::new(self.name("messages/complete", ns), json!([self.message(&finalize(&m))])));
        }
        out
    }

    fn task_done(&mut self, node: &str, ns: &[String]) -> Vec<SseEvent> {
        let ids: Vec<String> = self.acc.iter().filter(|(_, a)| a.node == node && a.ns == ns).map(|(k, _)| k.clone()).collect();
        let mut out = Vec::new();
        for id in ids {
            if let Some(a) = self.acc.shift_remove(&id) {
                out.push(SseEvent::new(self.name("messages/complete", &a.ns), json!([self.message(&finalize(&a.message))])));
            }
        }
        out
    }

    /// `messages/complete` for every message still accumulating (end of the run).
    pub fn flush(&mut self) -> Vec<SseEvent> {
        let all: Vec<Acc> = self.acc.drain(..).map(|(_, a)| a).collect();
        all.iter().map(|a| SseEvent::new(self.name("messages/complete", &a.ns), json!([self.message(&finalize(&a.message))]))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modes(v: &[&str]) -> ModeSet {
        ModeSet::parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn mode_validation() {
        assert_eq!(ModeSet::parse(&["events".into()]).unwrap_err().code, "unsupported_stream_mode");
        assert_eq!(ModeSet::parse(&["lifecycle".into()]).unwrap_err().param.as_deref(), Some("stream_mode"));
        let m = modes(&["messages", "updates"]);
        assert!(m.wants_event("messages/partial|sub:1") && m.wants_event("updates") && !m.wants_event("values") && m.wants_event("end"));
        assert!(m.engine_modes(false).contains(&StreamMode::Values));
    }

    #[test]
    fn messages_accumulate() {
        let mut mp = EventMapper::new(modes(&["messages"]), false, vec!["messages".into()], WireMessages::LangChain, "r");
        let md = json!({"langgraph_node": "agent", "langgraph_checkpoint_ns": "agent:1"});
        let ev = |content: &str| StreamEvent::Messages { ns: vec![], message: json!({"role": "assistant", "chunk": true, "id": "m1", "content": content}), metadata: md.clone() };
        let a = mp.map(&ev("Hel"));
        assert_eq!(a.iter().map(|e| e.event.as_str()).collect::<Vec<_>>(), ["messages/metadata", "messages/partial"]);
        assert_eq!(a[0].data["m1"]["metadata"]["langgraph_node"], "agent");
        let b = mp.map(&ev("lo"));
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].data[0]["content"], "Hello");
        assert_eq!(b[0].data[0]["type"], "ai");
        // the task finishing completes the leftover message
        let c = mp.map(&StreamEvent::Updates { ns: vec![], data: json!({"agent": {}}) });
        assert_eq!(c[0].event, "messages/complete");
        assert_eq!(c[0].data[0]["content"], "Hello");
        assert!(mp.flush().is_empty());
        // tool call chunks merge by index
        let t1 = json!({"role": "assistant", "chunk": true, "id": "m2", "tool_calls": [{"index": 0, "id": "c1", "name": "f", "arguments": "{\"a\""}]});
        let t2 = json!({"role": "assistant", "chunk": true, "id": "m2", "tool_calls": [{"index": 0, "arguments": ": 1}"}]});
        mp.map(&StreamEvent::Messages { ns: vec![], message: t1, metadata: md.clone() });
        let p = mp.map(&StreamEvent::Messages { ns: vec![], message: t2, metadata: md.clone() });
        assert_eq!(p[0].data[0]["tool_calls"][0]["args"], json!({"a": 1}));
        assert_eq!(mp.flush().len(), 1);
    }

    #[test]
    fn namespaces_and_errors() {
        let mut mp = EventMapper::new(modes(&["values", "custom"]), true, vec![], WireMessages::LangChain, "r");
        let e = mp.map(&StreamEvent::Custom { ns: vec!["sub:abc".into()], data: json!(1) });
        assert_eq!(e[0].event, "custom|sub:abc");
        let mut mp = EventMapper::new(modes(&["custom"]), false, vec![], WireMessages::LangChain, "r");
        assert_eq!(mp.map(&StreamEvent::Custom { ns: vec!["sub:abc".into()], data: json!(1) })[0].event, "custom");
        assert_eq!(error_kind(&GraphError::Recursion { limit: 3 }).0, "GraphRecursionError");
        assert_eq!(error_kind(&GraphError::Node { node: "n".into(), task_id: "t".into(), source: Box::new(NodeError::failed("x")) }).0, "NodeError");
        assert_eq!(strip_pregel(&json!({"a": {"__pregel_x": 1, "b": 2}})), json!({"a": {"b": 2}}));
    }
}
