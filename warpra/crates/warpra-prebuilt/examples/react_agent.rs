//! Prebuilt ReAct agent on `warpra` with a SQLite checkpointer and human-in-the-loop.
//!
//! The agent pauses before running tools (`interrupt_before_tools`). The first process "exits"
//! while paused; a second one opens the same SQLite file, inspects the pending tool call and
//! resumes the thread. Models are scripted (`FakeChatModel`), so it runs offline.
//!
//! Run with `cargo run -p warpra-prebuilt --example react_agent`.

use std::sync::Arc;

use nexura_core::{FnTool, Tool, ToolCall, ToolOutput, ToolSpec};
use nexura_llm::fake::{FakeChatModel, Response};
use warpra::RunConfig;
use warpra_checkpoint_sqlite::SqliteSaver;
use warpra_prebuilt::{create_react_agent, AgentOptions};
use serde_json::{json, Value};

fn weather_tool() -> Arc<dyn Tool> {
    Arc::new(FnTool::new(
        ToolSpec::new("weather", "Get the weather for a city", json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})),
        |args, _ctx| async move { Ok(ToolOutput::text(format!("sunny in {}", args["city"].as_str().unwrap_or("?")))) },
    ))
}

fn last_text(state: &Value) -> String {
    state["messages"].as_array().and_then(|m| m.last()).and_then(|m| m["content"].as_str()).unwrap_or_default().to_string()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("agent.db");
    let cfg = RunConfig::thread("trip-42");

    // Process 1: the model asks for a tool call; the graph stops before executing it.
    {
        let saver = Arc::new(SqliteSaver::from_path(&db).await?);
        let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![ToolCall::new("c1", "weather", json!({"city": "Lisbon"}))])]));
        let agent = create_react_agent(model, vec![weather_tool()], AgentOptions::new().prompt("You are a travel assistant").checkpointer(saver).interrupt_before_tools())?;
        let out = agent.invoke(json!({"messages": [{"role": "user", "content": "Weather in Lisbon?"}]}), cfg.clone()).await?;
        let pending = agent.get_state(&cfg, false).await?;
        println!("paused; next nodes = {:?}; messages so far = {}", pending.next, out.value["messages"].as_array().map_or(0, Vec::len));
        assert_eq!(pending.next, ["tools"]);
    }

    // Process 2: reopen the database, approve by resuming (input `()` continues from the checkpoint).
    let saver = Arc::new(SqliteSaver::from_path(&db).await?);
    let model = Arc::new(FakeChatModel::new(vec![Response::text("It is sunny in Lisbon.")]));
    let agent = create_react_agent(model, vec![weather_tool()], AgentOptions::new().checkpointer(saver).interrupt_before_tools())?;
    let out = agent.invoke((), cfg.clone()).await?;
    println!("resumed; final answer: {}", last_text(&out.value));
    assert_eq!(last_text(&out.value), "It is sunny in Lisbon.");
    Ok(())
}
