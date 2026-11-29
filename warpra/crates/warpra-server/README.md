# warpra-server

An HTTP server for graphs built with `warpra`. It serves assistants, threads, runs, crons and a
key-value store over REST and server-sent events, with persistence in memory, SQLite or Postgres.
It works with the official Python client and `RemoteGraph`; any other language can use the HTTP
API directly.

## Serve your own graphs

```rust,no_run
use warpra::{CompileOpts, NodeCtx, NodeError, StateGraph, END, START};
use warpra_server::{GraphContext, Server};
use serde_json::{json, Value};

# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
Server::builder()
    .graph("echo", |ctx: GraphContext| async move {
        let mut g = StateGraph::new().last_value("text");
        g.add_node_fn("echo", |s: Value, _c: NodeCtx| async move {
            Ok::<Value, NodeError>(json!({"text": format!("{} echoed", s["text"].as_str().unwrap_or(""))}))
        })?;
        g.add_edge(START, "echo")?;
        g.add_edge("echo", END)?;
        g.compile(CompileOpts::new().checkpointer(ctx.checkpointer.clone()).store(ctx.store.clone()))
    })
    .build()?
    .serve()
    .await?;
# Ok(())
# }
```

Clients start runs on threads and stream the events back:

```sh
export WARPRA_API_KEYS=dev-key-0123456789abcdefghij
cargo run            # your binary, listening on 127.0.0.1:8000
```

## The `warpra-server` binary

The binary serves declarative agents defined in a config file, without writing Rust:

```sh
WARPRA_CONFIG=warpra.json warpra-server serve    # also: healthcheck, migrate, check-config
```

Every setting has a `WARPRA_*` environment variable. Docker Compose with Postgres is in `deploy/warpra/`.

## What it does

* **Assistants, threads and runs**: create, stream, wait, batch, join and cancel runs, stateless or on a
  thread; thread state, history, copy, prune and TTL; multitask strategies (`reject`, `enqueue`,
  `interrupt`, `rollback`) for a second run on a busy thread.
* **Streaming**: `values`, `updates`, `messages`, `messages-tuple`, `custom`, `checkpoints`, `tasks`,
  `debug` and `tools`, with `Last-Event-ID` replay for resumable streams.
* **Human in the loop**: interrupts, `command.resume` by value or by interrupt id, `interrupt_before`
  and `interrupt_after`.
* **Crons and webhooks**: 5-field schedules in any IANA timezone; webhooks signed with HMAC-SHA256 that
  cannot reach private, loopback or metadata addresses.
* **Operations**: API-key auth, CORS, worker pools with leases and heartbeats, recovery after a restart,
  graceful drain on SIGTERM, and several replicas against one Postgres database.

## Features

| Feature | Default | Effect |
|---|---|---|
| `providers` | on | Registers the model providers (OpenAI and OpenAI-compatible APIs, Anthropic, Gemini and Vertex AI, Cohere, Amazon Bedrock, Ollama) for declarative agents. Without it, only the offline `fake:` models are available. |

## Not supported yet

* The v3 thread protocol (`threads.stream`, `/commands`, `/stream/events`) and WebSockets answer 501.
* The `events` and `lifecycle` stream modes answer 422.
* Thread and assistant ids must be UUIDs.

## Tests

```sh
cargo test -p warpra-server
NEXURA_TEST_POSTGRES_URL=postgres://... cargo test -p warpra-server -- --ignored   # Postgres and multi-replica
```

Documentation: https://warpra.liceron.in/docs/server/overview/
