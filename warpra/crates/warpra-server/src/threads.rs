//! Thread state helpers shared by the thread routes and the run worker: graph resolution for a thread,
//! `StateSnapshot` -> ThreadState (spec 3.6), the cached thread state and its status (spec 7.3).

use warpra::{Pregel, RunConfig, StateSnapshot, TaskState};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::db::{AssistantRow, ThreadRow, ThreadStateCache};
use crate::error::ApiError;
use crate::model::{CheckpointAddr, CheckpointIn, ThreadState, ThreadTask};
use crate::registry::{Access, GraphContext, GraphSpec};
use crate::state::AppState;
use crate::wire::values_to_wire;

/// A graph built for a request, with its registry entry.
pub struct BuiltGraph {
    /// Graph id.
    pub graph_id: String,
    /// Compiled graph (with the server's checkpointer and store).
    pub graph: Pregel,
    /// Registry entry (message keys, wire shape).
    pub spec: GraphSpec,
}

/// Build `graph_id` for `assistant` (or the graph's default assistant, synthesised when absent).
pub async fn build_graph(
    state: &AppState,
    graph_id: &str,
    assistant: Option<&AssistantRow>,
    access: Access,
    user_id: Option<String>,
    configurable: Map<String, Value>,
) -> Result<BuiltGraph, ApiError> {
    let spec = state.registry.get(graph_id).cloned().ok_or_else(|| ApiError::not_found("graph_not_found", format!("graph '{graph_id}' is not registered")))?;
    let default_row;
    let a = match assistant {
        Some(a) => a,
        None => {
            let id = crate::util::default_assistant_id(graph_id);
            default_row = match state.meta.get_assistant(id).await? {
                Some(r) => r,
                None => crate::api::assistants::default_assistant_row(graph_id, spec.description.clone()),
            };
            &default_row
        }
    };
    let mut cfgable = a.config.get("configurable").and_then(Value::as_object).cloned().unwrap_or_default();
    for (k, v) in configurable {
        cfgable.insert(k, v);
    }
    let ctx = GraphContext {
        graph_id: graph_id.to_string(),
        assistant: AppState::assistant_view(a),
        checkpointer: state.saver.clone(),
        store: state.store.clone(),
        access,
        is_for_execution: access == Access::CreateRun,
        user_id,
        configurable: cfgable,
    };
    let graph = state.registry.build(graph_id, ctx).await?;
    Ok(BuiltGraph { graph_id: graph_id.to_string(), graph, spec })
}

/// The graph of a thread (`metadata.graph_id`) built for its assistant (`metadata.assistant_id` when it
/// exists and belongs to the graph, else the default assistant). `None` when the thread has no graph.
pub async fn graph_for_thread(state: &AppState, thread: &ThreadRow, access: Access, user_id: Option<String>) -> Result<Option<BuiltGraph>, ApiError> {
    let Some(graph_id) = thread.metadata.get("graph_id").and_then(Value::as_str) else { return Ok(None) };
    let assistant = match thread.metadata.get("assistant_id").and_then(Value::as_str).and_then(|s| Uuid::parse_str(s).ok()) {
        Some(id) => state.meta.get_assistant(id).await?.filter(|a| a.graph_id == graph_id),
        None => None,
    };
    Ok(Some(build_graph(state, graph_id, assistant.as_ref(), access, user_id, Map::new()).await?))
}

/// Run config addressing a checkpoint of a thread.
pub fn run_config(thread_id: Uuid, c: Option<&CheckpointIn>) -> RunConfig {
    let mut cfg = RunConfig::thread(thread_id.to_string());
    if let Some(c) = c {
        cfg.checkpoint_ns = c.checkpoint_ns.clone().unwrap_or_default();
        cfg.checkpoint_id = c.checkpoint_id.clone().filter(|s| !s.is_empty());
        if let Some(m) = &c.checkpoint_map {
            cfg.checkpoint_map = m.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect();
        }
    }
    cfg
}

/// 422 `checkpoint_thread_mismatch` when a request checkpoint names another thread.
pub fn check_checkpoint_thread(thread_id: Uuid, c: Option<&CheckpointIn>) -> Result<(), ApiError> {
    if let Some(t) = c.and_then(|c| c.thread_id.as_deref()) {
        if Uuid::parse_str(t).ok() != Some(thread_id) {
            return Err(ApiError::unprocessable("checkpoint_thread_mismatch", "checkpoint.thread_id differs from the thread in the path").with_param("checkpoint.thread_id"));
        }
    }
    Ok(())
}

/// Response form of a checkpoint address (spec 3.5).
pub fn addr(c: &RunConfig) -> CheckpointAddr {
    CheckpointAddr {
        thread_id: c.thread_id.clone().unwrap_or_default(),
        checkpoint_ns: c.checkpoint_ns.clone(),
        checkpoint_id: c.checkpoint_id.clone(),
        checkpoint_map: Some(c.checkpoint_map.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect()),
    }
}

/// `"{type}: {message}"` of a recorded task error (spec 3.6).
pub fn task_error_string(e: &Value) -> String {
    match e {
        Value::String(s) => s.clone(),
        Value::Object(o) => {
            let ty = o.get("error").or_else(|| o.get("type")).and_then(Value::as_str).unwrap_or("NodeError");
            let msg = o.get("message").and_then(Value::as_str).map(String::from).unwrap_or_else(|| e.to_string());
            format!("{ty}: {msg}")
        }
        other => format!("NodeError: {other}"),
    }
}

fn interrupt_json(i: &warpra::Interrupt) -> Value {
    serde_json::json!({"value": i.value, "id": i.id})
}

/// ThreadState of a snapshot (spec 3.6), values wire-converted per the graph's settings.
pub fn snapshot_to_wire(s: &StateSnapshot, spec: &GraphSpec) -> ThreadState {
    let tasks = s
        .tasks
        .iter()
        .map(|t| {
            let (checkpoint, state) = match &t.state {
                Some(TaskState::Config(c)) => (
                    Some(CheckpointAddr { thread_id: c.thread_id.clone(), checkpoint_ns: c.checkpoint_ns.clone(), checkpoint_id: c.checkpoint_id.clone(), checkpoint_map: Some(Map::new()) }),
                    None,
                ),
                Some(TaskState::Snapshot(sub)) => (Some(addr(&sub.config)), Some(Box::new(snapshot_to_wire(sub, spec)))),
                None => (None, None),
            };
            ThreadTask {
                id: t.id.clone(),
                name: t.name.clone(),
                error: t.error.as_ref().map(task_error_string),
                interrupts: t.interrupts.iter().map(interrupt_json).collect(),
                checkpoint,
                state,
                result: t.result.as_ref().map(|r| values_to_wire(r, &spec.message_keys, spec.wire)),
            }
        })
        .collect();
    ThreadState {
        values: values_to_wire(&s.values, &spec.message_keys, spec.wire),
        next: s.next.clone(),
        checkpoint: addr(&s.config),
        metadata: s.metadata.as_ref().map(|m| m.to_value()).filter(Value::is_object).unwrap_or_else(|| Value::Object(Map::new())),
        created_at: s.created_at.clone(),
        parent_checkpoint: s.parent_config.as_ref().map(addr),
        tasks,
        interrupts: s.interrupts.iter().map(interrupt_json).collect(),
    }
}

/// ThreadState of a thread without checkpoints (spec 3.6 empty forms).
pub fn empty_state(thread_id: Uuid) -> ThreadState {
    ThreadState {
        values: Value::Object(Map::new()),
        next: Vec::new(),
        checkpoint: CheckpointAddr { thread_id: thread_id.to_string(), checkpoint_ns: String::new(), checkpoint_id: None, checkpoint_map: Some(Map::new()) },
        metadata: Value::Object(Map::new()),
        created_at: None,
        parent_checkpoint: None,
        tasks: Vec::new(),
        interrupts: Vec::new(),
    }
}

/// `{task_id: [Interrupt]}` of a snapshot (tasks with interrupts only).
pub fn interrupts_by_task(s: &StateSnapshot) -> Value {
    let mut m = Map::new();
    for t in &s.tasks {
        if !t.interrupts.is_empty() {
            m.insert(t.id.clone(), Value::Array(t.interrupts.iter().map(interrupt_json).collect()));
        }
    }
    Value::Object(m)
}

/// The cache stored on the thread row for a root snapshot.
pub fn cache_of(s: &StateSnapshot, spec: &GraphSpec, clear_error: bool) -> ThreadStateCache {
    let has_checkpoint = s.metadata.is_some();
    ThreadStateCache {
        values: has_checkpoint.then(|| values_to_wire(&s.values, &spec.message_keys, spec.wire)),
        interrupts: interrupts_by_task(s),
        has_next: !s.next.is_empty(),
        clear_error,
        error: s.tasks.iter().find_map(|t| t.error.as_ref()).map(task_error_value),
    }
}

/// `{error, message}` of a recorded task error (status rule 2 input, `include=error`).
pub fn task_error_value(e: &Value) -> Value {
    let s = task_error_string(e);
    match s.split_once(": ") {
        Some((ty, msg)) if !ty.contains(' ') => serde_json::json!({"error": ty, "message": msg}),
        _ => serde_json::json!({"error": "NodeError", "message": s}),
    }
}

/// Re-read the latest root state of a thread and store values / interrupts / `has_next`, bump
/// `state_updated_at` and recompute the status (spec 7.3). Returns the updated row and the snapshot.
pub async fn refresh_thread_cache(state: &AppState, thread_id: Uuid, g: &BuiltGraph, clear_error: bool) -> Result<(Option<ThreadRow>, StateSnapshot), ApiError> {
    let snap = g.graph.get_state(&RunConfig::thread(thread_id.to_string()), false).await.map_err(crate::error::from_graph_error)?;
    let row = state.meta.set_thread_state(thread_id, &cache_of(&snap, &g.spec, clear_error)).await?;
    Ok((row, snap))
}

/// Project a ThreadState (spec 3.6 `select`): top-level fields, or `values.<key>` to restrict values.
pub fn project_state(v: Value, select: &[String]) -> Result<Value, ApiError> {
    const FIELDS: [&str; 8] = ["values", "next", "tasks", "checkpoint", "metadata", "created_at", "parent_checkpoint", "interrupts"];
    if select.is_empty() {
        return Ok(v);
    }
    let Value::Object(o) = v else { return Ok(v) };
    let mut out = Map::new();
    let mut value_keys: Vec<&str> = Vec::new();
    for f in select {
        if let Some(k) = f.strip_prefix("values.") {
            value_keys.push(k);
        } else if !FIELDS.contains(&f.as_str()) {
            return Err(ApiError::invalid_field("select", format!("unknown select field '{f}'")));
        }
    }
    for (k, x) in o {
        if k == "values" && !value_keys.is_empty() && !select.iter().any(|s| s == "values") {
            let restricted: Map<String, Value> = x.as_object().map(|m| m.iter().filter(|(vk, _)| value_keys.contains(&vk.as_str())).map(|(a, b)| (a.clone(), b.clone())).collect()).unwrap_or_default();
            out.insert(k, Value::Object(restricted));
        } else if select.iter().any(|s| s == &k) {
            out.insert(k, x);
        }
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn select_and_errors() {
        let st = serde_json::to_value(empty_state(Uuid::nil())).unwrap();
        let keys: Vec<String> = st.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["values", "next", "checkpoint", "metadata", "created_at", "parent_checkpoint", "tasks", "interrupts"]);
        assert_eq!(st["checkpoint"], json!({"thread_id": Uuid::nil().to_string(), "checkpoint_ns": "", "checkpoint_id": null, "checkpoint_map": {}}));
        let v = json!({"values": {"messages": [1], "other": 2}, "next": []});
        assert_eq!(project_state(v.clone(), &["values.messages".into()]).unwrap(), json!({"values": {"messages": [1]}}));
        assert_eq!(project_state(v.clone(), &["next".into()]).unwrap(), json!({"next": []}));
        assert!(project_state(v, &["bogus".into()]).is_err());
        assert_eq!(task_error_string(&json!({"message": "boom"})), "NodeError: boom");
        assert_eq!(task_error_string(&json!({"error": "ValueError", "message": "x"})), "ValueError: x");
    }
}
