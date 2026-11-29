# warpra

The Warpra engine: stateful agent graphs in Rust. You describe state as named **channels**, add async
nodes and edges with `StateGraph`, and compile it into a graph that saves a checkpoint after every step.
Runs can pause for a person, resume, rewind to an earlier step, fork, and stream what they do.

Checkpoint savers for SQLite and Postgres, the prebuilt ReAct agent and the HTTP server live in their
own crates and build on the traits defined here.

## Example

```rust
use warpra::*;
use warpra::graph::reducers;
use serde_json::{json, Value};

# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
let mut g = StateGraph::new()
    .last_value("topic")
    .reducer_with_initial("log", reducers::append, json!([]));
g.add_node_fn("draft", |s: Value, _ctx: NodeCtx| async move {
    Ok::<Value, NodeError>(json!({"log": [format!("draft about {}", s["topic"])]}))
})?;
g.add_node_fn("review", |_s: Value, ctx: NodeCtx| async move {
    let verdict = ctx.interrupt(json!("approve?"))?;      // pauses the run until resumed
    Ok::<Value, NodeError>(json!({"log": [format!("verdict: {verdict}")]}))
})?;
g.add_edge(START, "draft")?.add_edge("draft", "review")?.add_edge("review", END)?;

let app = g.compile(CompileOpts::new().checkpointer(std::sync::Arc::new(InMemorySaver::new())))?;
let cfg = RunConfig::thread("t1");
let paused = app.invoke(json!({"topic": "rust"}), cfg.clone()).await?;   // paused.interrupts[0].value == "approve?"
let done = app.invoke(Command::new().resume("yes"), cfg).await?;         // done.value["log"] has both entries
# let _ = (paused, done); Ok(()) }
```

Runnable examples, both offline:

```sh
cargo run -p warpra --example chatbot          # agent and tool loop with a fake model, token streaming
cargo run -p warpra --example human_approval   # interrupt, Command::resume and Command::goto
```

## Layout

| Module | Contents |
|---|---|
| `types` | `START`/`END`, constants, `Version`, `Send` (exported as `SendPacket` at the root), `Command`, `Interrupt`, `RetryPolicy`, `TimeoutPolicy`, `CachePolicy`, `Durability`, `StreamMode`, `RunConfig`, `NodeOutput`, ... |
| `channels` | `Channel` trait; `LastValue`, `LastValueAfterFinish`, `Topic`, `BinaryOperatorAggregate`, `EphemeralValue`, `NamedBarrierValue` (+after-finish), `UntrackedValue`, `AnyValue` |
| `graph` | `StateGraph` builder + `compile`, built-in `reducers`, `add_messages` / `remove_message`, Mermaid export |
| `pregel` | `Pregel` engine (`invoke`, `stream`, `get_state`, `get_state_history`, `update_state`, `bulk_update_state`), `NodeCtx`, `apply_writes`, `prepare_next_tasks`, cache |
| `checkpoint` | `CheckpointSaver` trait, `Checkpoint`/`CheckpointMetadata`/`CheckpointTuple`, `InMemorySaver`, `Serde`/`JsonSerde`, `uuid6`, `write_idx`, `writes_sort_key` |
| `store` | `BaseStore` trait, `InMemoryStore` with optional vector index (`nexura_core::EmbeddingModel`, cosine similarity) |
| `stream` | `StreamEvent` enum, `StreamWriter`, `ToolEvent` payload builders |
| `func` | `Entrypoint`, `TaskDef`, `NodeCtx::call` (functional API) |

## What it does

* **State** is a `serde_json::Value` with one channel per key. Reducers say how writes to a key combine
  (`last_value`, `append`, `add_messages`, or your own). A typed layer is available through
  `StateGraph::<S>` for `S: Serialize + DeserializeOwned`.
* **Engine**: supersteps that run ready nodes concurrently on tokio, `Send` for map-reduce fan-out,
  `Command` for `goto`, `update`, `resume` and jumping to a parent graph, recursion limits, retry
  policies with backoff, per-node caching, deferred nodes and subgraphs.
* **Interrupts**: `ctx.interrupt(payload)?` stops the run and saves it. Resume with
  `Command::resume(value)`, or by interrupt id with `Command::resume_map`. Static breakpoints with
  `interrupt_before` and `interrupt_after`.
* **Checkpoints and time travel**: every step is saved per thread. Read the history, replay from any
  checkpoint, or change the state with `update_state` and continue on a fork. `Durability::{Sync, Async, Exit}`
  controls when checkpoints are written.
* **Streaming**: `values`, `updates`, `checkpoints`, `tasks`, `debug`, `messages`, `custom` and `tools`
  modes, several at once, with subgraph namespaces. Dropping the stream cancels the run.
* **Timeouts and error handlers**: per-node `run_timeout` and `idle_timeout`, heartbeats, and error-handler
  nodes that can recover from a failed node and route the graph on.
* **Runtime context and store**: pass per-run context with `RunConfig::with_context`, and keep long-term
  memory in a `BaseStore` (`InMemoryStore` with optional vector search here, SQLite and Postgres in the
  saver crates).
* **Functional API**: `Entrypoint` and tasks for workflows written as plain async functions.

## Modules

| Module | Contents |
|---|---|
| `types` | `START`, `END`, `Command`, `Interrupt`, `RetryPolicy`, `TimeoutPolicy`, `CachePolicy`, `Durability`, `StreamMode`, `RunConfig` |
| `channels` | `Channel` trait and the built-in channels (`LastValue`, `Topic`, `BinaryOperatorAggregate`, `EphemeralValue`, ...) |
| `graph` | `StateGraph` builder and `compile`, built-in `reducers`, `add_messages`, Mermaid export |
| `pregel` | the engine: `invoke`, `stream`, `get_state`, `get_state_history`, `update_state`, `NodeCtx` |
| `checkpoint` | `CheckpointSaver` trait, `Checkpoint` types, `InMemorySaver` |
| `store` | `BaseStore` trait, `InMemoryStore` with optional vector index |
| `stream` | `StreamEvent`, `StreamWriter`, tool event payloads |
| `func` | `Entrypoint`, `TaskDef` (functional API) |

Documentation: https://warpra.liceron.in/docs/getting-started/
