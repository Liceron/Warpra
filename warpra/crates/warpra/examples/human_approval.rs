//! Human-in-the-loop approval: a node pauses with `interrupt()`, the caller resumes with
//! `Command::resume`, and the node routes with `Command::goto`.
//!
//! Run with `cargo run -p warpra --example human_approval`.

use std::sync::Arc;

use warpra::*;
use serde_json::{json, Value};

fn build() -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("draft").last_value("approved").last_value("sent");
    g.add_node("write", node_fn(|_s: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"draft": "Dear customer, your refund is on its way."})) }))?;
    g.add_node_with(
        "review",
        node_fn(|s: Value, ctx: NodeCtx| async move {
            // The node re-runs from the top on resume; `interrupt` returns the human's answer then.
            let decision = ctx.interrupt(json!({"question": "Send this email?", "draft": s["draft"]}))?;
            let approved = decision == json!("approve");
            Ok::<_, NodeError>(Command::new().update(json!({"approved": approved})).goto(if approved { "send" } else { END }))
        }),
        NodeOpts::new().destinations(["send"]),
    )?;
    g.add_node("send", node_fn(|s: Value, _c: NodeCtx| async move {
        println!("  -> sending: {}", s["draft"]);
        Ok::<Value, NodeError>(json!({"sent": true}))
    }))?;
    g.add_edge(START, "write")?.add_edge("write", "review")?.add_edge("send", END)?;
    g.compile(CompileOpts::new().checkpointer(Arc::new(InMemorySaver::new())))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let app = build()?;
    for (thread, answer) in [("approved-thread", "approve"), ("rejected-thread", "reject")] {
        println!("== {thread}");
        let cfg = RunConfig::thread(thread);
        let out = app.invoke(json!({}), cfg.clone()).await?;
        let interrupt = &out.interrupts[0];
        println!("  paused with: {}", interrupt.value);
        let state = app.get_state(&cfg, false).await?;
        println!("  next = {:?}", state.next);

        let out = app.invoke(Command::new().resume(answer), cfg.clone()).await?;
        println!("  final state: {}", out.value);
    }
    Ok(())
}
