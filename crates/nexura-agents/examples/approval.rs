//! Human-in-the-loop: a refund tool needs approval, the run pauses, the reviewer approves the
//! exact action by digest (also after a JSON round trip through storage), and the run resumes.
//!
//! Run with `cargo run -p nexura-agents --example approval`.

#[path = "support/mod.rs"]
mod support;

use std::sync::Arc;

use async_trait::async_trait;
use nexura_agents::{Agent, AgentTool, Decisions, RunContext, RunInterruption, RunStatus, RunTool, Runner};
use nexura_core::{Result, ToolEffect, ToolOutput, ToolSpec};
use parking_lot::Mutex;
use serde_json::{json, Value};
use support::{call_tool, say, FakeModel};

/// Application dependencies handed to every tool through `RunContext`.
struct Shop {
    refunds: Mutex<Vec<String>>,
}

struct Refund;

#[async_trait]
impl RunTool for Refund {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "refund",
            "Refund an order.",
            json!({"type":"object","required":["order_id","amount"],"properties":{"order_id":{"type":"string"},"amount":{"type":"number"}}}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }
    async fn call(&self, args: Value, ctx: &RunContext) -> Result<ToolOutput> {
        let shop = ctx.deps::<Arc<Shop>>().expect("Shop dependency");
        shop.refunds.lock().push(format!("{}:{}", args["order_id"], args["amount"]));
        Ok(ToolOutput::text("refunded"))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = FakeModel::new(vec![call_tool("c1", "refund", json!({"order_id": "A-1", "amount": 250.0})), say("Refunded 250.")]);
    // Only refunds above 100 need a human; smaller ones run straight through.
    let refund = AgentTool::from_run_tool(Arc::new(Refund)).requires_approval_if(|_, args| args["amount"].as_f64().unwrap_or(0.0) > 100.0);
    let agent = Agent::builder("Support").instructions("Refund when asked.").model(model).agent_tool(refund).build()?;

    // The secret signs interruptions, so they can travel through untrusted storage.
    let runner = Runner::builder().approval_signing_secret("change-me-in-production").build()?;
    let shop = Arc::new(Shop { refunds: Mutex::new(Vec::new()) });
    let cfg = nexura_agents::RunConfig::default().with_deps(shop.clone());

    let result = runner.run_with(&agent, "Refund order A-1 for 250", cfg.clone()).await?;
    assert_eq!(result.status, RunStatus::Paused);
    assert!(shop.refunds.lock().is_empty(), "nothing ran before approval");

    // Persist the pause (database, queue, ...) and load it later, maybe in another process.
    let saved = result.interruption.as_ref().expect("paused run has an interruption").to_json()?;
    let paused = RunInterruption::from_json(&saved)?;
    for call in &paused.pending {
        println!("needs approval: {} {}", call.name, call.arguments);
    }

    // The reviewer approves exactly this action: the digest binds run, pause and arguments.
    let digests = paused.pending_digests()?;
    let decisions = paused.pending.iter().fold(Decisions::new(), |d, c| d.approve(c.id.clone(), digests[&c.id].clone()));
    let result = runner.resume_with(&agent, &paused, decisions, cfg).await?;
    println!("{} (refunds: {:?})", result.final_output, shop.refunds.lock());
    assert_eq!(result.status, RunStatus::Completed);
    Ok(())
}
