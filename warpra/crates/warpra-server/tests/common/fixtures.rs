//! Fixture graphs of spec 15.2 (`agent`, `echo`, `slow`, `fail`, `parent_cmd`) plus `recorder` (counts
//! executions per run id for the no-double-run test), and SSE helpers.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use warpra::{Command, CompileOpts, GraphError, NodeCtx, NodeError, NodeOutput, Pregel, StateGraph, ToolEvent, END, START};
use warpra_server::GraphContext;
use serde_json::{json, Value};

fn append(a: Value, b: Value) -> Result<Value, GraphError> {
    let mut v = a.as_array().cloned().unwrap_or_default();
    match b {
        Value::Array(x) => v.extend(x),
        Value::Null => {}
        other => v.push(other),
    }
    Ok(Value::Array(v))
}

fn opts(ctx: &GraphContext) -> CompileOpts {
    CompileOpts::new().checkpointer(ctx.checkpointer.clone()).store(ctx.store.clone())
}

/// Port of the SDK integration fixture: `stream_message -> call_tool -> ask_human -> subgraph`.
pub async fn agent(ctx: GraphContext) -> Result<Pregel, GraphError> {
    // `items` is a plain value inside the subgraph, so its output carries only the new entry and the
    // parent's append reducer adds it once
    let mut sub = StateGraph::new().messages("messages").last_value("value").last_value("items");
    sub.add_node_fn("sub_step", |_s: Value, c: NodeCtx| async move {
        c.writer().write(json!({"name": "progress"}));
        Ok::<Value, NodeError>(json!({"items": ["sub"]}))
    })?;
    sub.add_edge(START, "sub_step")?;
    sub.add_edge("sub_step", END)?;
    let sub = sub.compile(CompileOpts::new())?;

    let mut g = StateGraph::new().messages("messages").last_value("value").reducer("items", append);
    g.add_node_fn("stream_message", |_s: Value, c: NodeCtx| async move {
        c.writer().write(json!({"name": "progress"}));
        for part in ["Hello", ", ", "world!"] {
            c.stream_message(json!({"role": "assistant", "chunk": true, "id": "ai-msg-1", "content": part}));
        }
        let full = json!({"role": "assistant", "content": "Hello, world!", "id": "ai-msg-1"});
        c.stream_message(full.clone());
        Ok::<Value, NodeError>(json!({"messages": [full], "items": ["streamed"]}))
    })?;
    g.add_node_fn("call_tool", |_s: Value, c: NodeCtx| async move {
        c.writer().write(json!({"name": "progress"}));
        c.stream_tool_event(ToolEvent::started("call-1", "lookup", Some(json!({"q": "x"}))));
        c.stream_tool_event(ToolEvent::finished("call-1", json!("x")));
        Ok::<Value, NodeError>(json!({"items": ["tool"], "value": "x", "messages": [{"role": "tool", "content": "x", "tool_call_id": "call-1", "id": "tool-msg-1"}]}))
    })?;
    g.add_node_fn("ask_human", |_s: Value, c: NodeCtx| async move {
        c.writer().write(json!({"name": "progress"}));
        let answer = c.interrupt("approve?")?;
        Ok::<Value, NodeError>(json!({"items": ["asked"], "value": answer}))
    })?;
    g.add_node("subgraph", sub)?;
    g.add_edge(START, "stream_message")?;
    g.add_edge("stream_message", "call_tool")?;
    g.add_edge("call_tool", "ask_human")?;
    g.add_edge("ask_human", "subgraph")?;
    g.add_edge("subgraph", END)?;
    g.compile(opts(&ctx))
}

/// `{text}` -> `{text: text + " echoed", access_context, is_for_execution}`.
pub async fn echo(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let access = ctx.access.as_str().to_string();
    let exec = ctx.is_for_execution;
    let mut g = StateGraph::new().last_value("text").last_value("access_context").last_value("is_for_execution");
    g.add_node_fn("echo", move |s: Value, _c: NodeCtx| {
        let access = access.clone();
        async move { Ok::<Value, NodeError>(json!({"text": format!("{} echoed", s["text"].as_str().unwrap_or("")), "access_context": access, "is_for_execution": exec})) }
    })?;
    g.add_edge(START, "echo")?;
    g.add_edge("echo", END)?;
    g.compile(opts(&ctx))
}

/// `steps` ticks (default 5) of `delay_ms` (default 200) each; every tick writes `custom {"tick": n}`.
pub async fn slow(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("count").last_value("steps").last_value("delay_ms");
    g.add_node_fn("tick", |s: Value, c: NodeCtx| async move {
        let delay = s["delay_ms"].as_u64().unwrap_or(200);
        tokio::time::sleep(Duration::from_millis(delay)).await;
        let n = s["count"].as_u64().unwrap_or(0) + 1;
        c.writer().write(json!({"tick": n}));
        Ok::<Value, NodeError>(json!({"count": n}))
    })?;
    g.add_edge(START, "tick")?;
    g.add_conditional_edges("tick", |s: &Value| if s["count"].as_u64().unwrap_or(0) < s["steps"].as_u64().unwrap_or(5) { "tick" } else { END }, None)?;
    g.compile(opts(&ctx))
}

/// Raises in its only node.
pub async fn fail(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("value");
    g.add_node_fn("boom", |_s: Value, _c: NodeCtx| async move { Err::<Value, NodeError>(NodeError::failed("boom: the node failed on purpose")) })?;
    g.add_edge(START, "boom")?;
    g.add_edge("boom", END)?;
    g.compile(opts(&ctx))
}

/// Root node returns `Command(graph=PARENT)`.
pub async fn parent_cmd(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("value");
    g.add_node_fn("jump", |_s: Value, _c: NodeCtx| async move {
        let mut c = Command::new().update(json!({"value": "from child"})).goto("next");
        c.graph = Some(Command::PARENT.to_string());
        Ok::<NodeOutput, NodeError>(NodeOutput::Command(c))
    })?;
    g.add_edge(START, "jump")?;
    g.add_edge("jump", END)?;
    g.compile(opts(&ctx))
}

/// Executions per run id (`recorder` graph).
pub static EXECUTIONS: LazyLock<Mutex<HashMap<String, usize>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Records its run id, then sleeps 50 ms.
pub async fn recorder(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("value");
    g.add_node_fn("record", |_s: Value, c: NodeCtx| async move {
        let id = c.config().run_id.clone().unwrap_or_default();
        *EXECUTIONS.lock().unwrap().entry(id).or_insert(0) += 1;
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok::<Value, NodeError>(json!({"value": "recorded"}))
    })?;
    g.add_edge(START, "record")?;
    g.add_edge("record", END)?;
    g.compile(opts(&ctx))
}

/// One parsed SSE frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub event: String,
    pub id: Option<String>,
    pub data: Value,
}

/// Parse an SSE body (comments skipped).
pub fn parse_sse(raw: &[u8]) -> Vec<Frame> {
    let text = String::from_utf8_lossy(raw);
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let mut event = None;
        let mut id = None;
        let mut data = None;
        for line in block.lines() {
            if let Some(v) = line.strip_prefix("event: ") {
                event = Some(v.to_string());
            } else if let Some(v) = line.strip_prefix("id: ") {
                id = Some(v.to_string());
            } else if let Some(v) = line.strip_prefix("data: ") {
                data = Some(serde_json::from_str(v).unwrap_or(Value::String(v.into())));
            }
        }
        if let Some(e) = event {
            out.push(Frame { event: e, id, data: data.unwrap_or(Value::Null) });
        }
    }
    out
}

/// Event names of frames.
pub fn names(f: &[Frame]) -> Vec<String> {
    f.iter().map(|x| x.event.clone()).collect()
}
