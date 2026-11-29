//! A chatbot-style agent loop with a fake model: `agent -> (tools -> agent)* -> END`.
//!
//! Run with `cargo run -p warpra --example chatbot`. The "model" is a closure, so no network
//! or API key is needed; swap it for a call to any `nexura_core::ChatModel`.

use std::sync::Arc;

use futures::StreamExt;
use warpra::*;
use serde_json::{json, Value};

type FakeModel = Arc<dyn Fn(&[Value]) -> Value + Send + Sync>;

/// Pretends to be an LLM: asks for the `add` tool once, then answers with the tool result.
fn fake_model() -> FakeModel {
    Arc::new(|history: &[Value]| {
        let last = history.last().cloned().unwrap_or(Value::Null);
        if last["role"] == "tool" {
            json!({"role": "assistant", "content": format!("The answer is {}.", last["content"].as_str().unwrap_or("?"))})
        } else {
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call-1", "name": "add", "arguments": {"a": 2, "b": 40}}
            ]})
        }
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = fake_model();
    let mut g = StateGraph::new().messages("messages");

    g.add_node_fn("agent", move |state: Value, ctx: NodeCtx| {
        let model = model.clone();
        async move {
            let history: Vec<Value> = state["messages"].as_array().cloned().unwrap_or_default();
            let reply = model(&history);
            // stream the reply token by token on the `messages` stream mode
            for word in reply["content"].as_str().unwrap_or("").split_inclusive(' ') {
                ctx.stream_message(json!({"role": "assistant", "content": word, "id": "live", "chunk": true}));
            }
            Ok::<Value, NodeError>(json!({"messages": [reply]}))
        }
    })?;

    g.add_node_fn("tools", |state: Value, _ctx: NodeCtx| async move {
        let last = state["messages"].as_array().and_then(|m| m.last()).cloned().unwrap_or(Value::Null);
        let mut out = Vec::new();
        for call in last["tool_calls"].as_array().cloned().unwrap_or_default() {
            let a = call["arguments"]["a"].as_i64().unwrap_or(0);
            let b = call["arguments"]["b"].as_i64().unwrap_or(0);
            out.push(json!({"role": "tool", "content": (a + b).to_string(), "tool_call_id": call["id"], "name": call["name"]}));
        }
        Ok::<Value, NodeError>(json!({"messages": out}))
    })?;

    g.add_edge(START, "agent")?;
    g.add_conditional_edges(
        "agent",
        |s: &Value| {
            let has_calls = s["messages"].as_array().and_then(|m| m.last()).is_some_and(|m| m["tool_calls"].as_array().is_some_and(|c| !c.is_empty()));
            if has_calls { "tools" } else { END }
        },
        Some(&[("tools", "tools"), (END, END)]),
    )?;
    g.add_edge("tools", "agent")?;

    let app = g.compile(CompileOpts::new().checkpointer(Arc::new(InMemorySaver::new())))?;
    println!("{}", app.draw_mermaid());

    // multi-turn conversation on one thread
    let cfg = RunConfig::thread("demo");
    let mut events = app.stream(json!({"messages": [{"role": "user", "content": "What is 2 + 40?"}]}), cfg.clone(), &[StreamMode::Updates, StreamMode::Messages], StreamOpts::default());
    while let Some(ev) = events.next().await {
        match ev? {
            StreamEvent::Updates { data, .. } => println!("update  : {data}"),
            StreamEvent::Messages { message, .. } => println!("token   : {}", message["content"]),
            _ => {}
        }
    }
    let out = app.invoke(json!({"messages": [{"role": "user", "content": "thanks"}]}), cfg.clone()).await?;
    let history = out.value["messages"].as_array().cloned().unwrap_or_default();
    println!("history has {} messages; last role = {}", history.len(), history.last().map_or(Value::Null, |m| m["role"].clone()));
    let state = app.get_state(&cfg, false).await?;
    println!("checkpoints so far: {}", app.get_state_history(&cfg, None, None, None).await?.len());
    println!("next nodes: {:?}", state.next);
    Ok(())
}
