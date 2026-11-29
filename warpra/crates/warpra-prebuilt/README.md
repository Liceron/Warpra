# warpra-prebuilt

Ready-made `warpra` building blocks for agents, over `nexura_core::{ChatModel, Tool}`.

```rust,no_run
use std::sync::Arc;
use warpra::RunConfig;
use warpra_prebuilt::{create_react_agent, AgentOptions};
# async fn demo(model: Arc<dyn nexura_core::ChatModel>, tools: Vec<Arc<dyn nexura_core::Tool>>) -> Result<(), Box<dyn std::error::Error>> {
let agent = create_react_agent(model, tools, AgentOptions::new().prompt("You are helpful").interrupt_before_tools())?;
let out = agent.invoke(serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}), RunConfig::thread("t1")).await?;
# let _ = out; Ok(()) }
```

A complete offline example with SQLite checkpoints and human approval:

```sh
cargo run -p warpra-prebuilt --example react_agent
```

## What it does

* `create_react_agent`: a model and tools loop with a prompt, structured output validated against a
  schema, pre- and post-model hooks, checkpointer and store, `interrupt_before` / `interrupt_after`,
  one task per tool call or one for all, chat-history validation, a step guard and `return_direct` tools.
  When the run streams `messages`, model tokens are streamed as they arrive.
* `ToolNode`: runs tool calls in parallel, with configurable error handling, approval interrupts for
  tools that require them, injected state and store, and `tools` stream events
  (`tool-started`, `tool-output-delta`, `tool-finished`, `tool-error`).
* `tools_condition` for routing, and `ValidationNode` for validating tool calls against their schemas.

Documentation: https://warpra.liceron.in/docs/prebuilt/react-agent/
