//! Offline quickstart: a fake model, a `#[tool]`, a handoff and streaming.
//!
//! Run with `cargo run -p nexura-agents --example quickstart`.

#[path = "support/mod.rs"]
mod support;

use futures::StreamExt;
use nexura_agents::{Agent, RunEventType, Runner};
use nexura_macros::tool;
use serde_json::json;
use std::sync::Arc;
use support::{call_tool, say, FakeModel};

/// Look up order delivery status.
///
/// # Arguments
/// * `order_id` - The order identifier.
#[tool(effect = "pure")]
async fn lookup_order(order_id: String) -> nexura_core::Result<serde_json::Value> {
    Ok(json!({"order_id": order_id, "status": "Out for Delivery"}))
}

#[tokio::main]
async fn main() -> nexura_core::Result<()> {
    // 1. The smallest agent: one canned reply.
    let agent = Agent::builder("Support").instructions("Be brief.").model(FakeModel::new(vec![say("Hello!")])).build()?;
    let result = Runner::new().run(&agent, "Hi").await?;
    println!("1. {}", result.final_output);
    assert_eq!(result.final_output, "Hello!");

    // 2. A tool call: the model asks for the tool, the runner executes it, the model answers.
    let model = FakeModel::new(vec![call_tool("c1", "lookup_order", json!({"order_id": "ORD-7"})), say("Your order is out for delivery.")]);
    let agent = Agent::builder("Support").instructions("Use tools.").model(model).tool(Arc::new(lookup_order())).build()?;
    let result = Runner::new().run(&agent, "Where is ORD-7?").await?;
    println!("2. {} (turns={}, tools={}, tokens={:?})", result.final_output, result.turns_count, result.tool_calls_count, result.usage.total_tokens);

    // 3. Handoff: a triage agent transfers the conversation to a specialist.
    let billing = Agent::builder("Billing").description("Handles refunds and invoices.").model(FakeModel::new(vec![say("Refund started.")])).build()?;
    let triage = Agent::builder("Triage")
        .model(FakeModel::new(vec![call_tool("h1", "transfer_to_billing", json!({"reason": "refund"}))]))
        .handoff_to(&billing)
        .build()?;
    let result = Runner::new().run(&triage, "I want my money back").await?;
    println!("3. {} via {:?}", result.final_output, result.agent_path);

    // 4. Streaming: every run is an ordered stream of events.
    let agent = Agent::builder("Support").model(FakeModel::new(vec![say("Streaming works.")])).build()?;
    let mut stream = Runner::new().run_streamed(&agent, "Hi");
    let mut kinds = Vec::new();
    while let Some(event) = stream.next().await {
        kinds.push(event?.kind);
    }
    assert_eq!(kinds.last(), Some(&RunEventType::RunCompleted));
    println!("4. {} events, first={:?}, last={:?}", kinds.len(), kinds[0], kinds[kinds.len() - 1]);
    Ok(())
}
