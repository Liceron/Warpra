<div align="center">

# Warpra

**Agent logic that can pause, and never forgets.**

Write your agent as a graph in Rust. Every step is saved, so a run can wait for a person,
pick up exactly where it stopped, or rewind to any earlier step. Serve it over HTTP when you are ready.

[Website](https://warpra.liceron.in) ·
[Documentation](https://warpra.liceron.in/docs/getting-started/) ·
[Quickstart](#quickstart) ·
[License](#license)

![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-c2412d)
![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-c2412d)
![Status: pre-release](https://img.shields.io/badge/status-pre--release-3a3dd6)

</div>

---

## Why Warpra

- **Every step saved.** State is written after each step, per thread, in memory, SQLite or Postgres.
  Nothing is lost when a run stops or the process restarts.
- **Pause for a person.** Any node can ask a question and stop the run. The answer can come seconds or
  days later, and the run continues from that exact point.
- **Rewind and fork.** Read the full history of a thread, go back to any step, change the state and try
  again.
- **Plain Rust.** Nodes are async functions that return only the keys they change. No DSL, no runtime to
  install.
- **Ready to serve.** `warpra-server` gives your graphs an HTTP API with threads, runs, streaming, crons
  and a store, and runs as several replicas on one Postgres database.

## Quickstart

You need Rust 1.85 or newer. Warpra is not on crates.io yet, so add it as a git dependency:

```toml
[dependencies]
warpra = { git = "https://github.com/Liceron/Warpra" }
serde_json = "1"
tokio = { version = "1", features = ["full"] }
```

A graph with two steps, where the second one waits for approval:

```rust
use std::sync::Arc;
use serde_json::{json, Value};
use warpra::graph::reducers;
use warpra::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = StateGraph::new()
        .last_value("topic")
        .reducer_with_initial("log", reducers::append, json!([]));

    g.add_node_fn("draft", |s: Value, _ctx: NodeCtx| async move {
        Ok::<Value, NodeError>(json!({"log": [format!("draft about {}", s["topic"])]}))
    })?;
    g.add_node_fn("review", |_s: Value, ctx: NodeCtx| async move {
        let verdict = ctx.interrupt(json!("approve?"))?; // pauses the run until resumed
        Ok::<Value, NodeError>(json!({"log": [format!("verdict: {verdict}")]}))
    })?;
    g.add_edge(START, "draft")?.add_edge("draft", "review")?.add_edge("review", END)?;

    let app = g.compile(CompileOpts::new().checkpointer(Arc::new(InMemorySaver::new())))?;
    let cfg = RunConfig::thread("t1");

    let paused = app.invoke(json!({"topic": "rust"}), cfg.clone()).await?;
    println!("paused with: {}", paused.interrupts[0].value); // "approve?"

    let done = app.invoke(Command::new().resume("yes"), cfg).await?;
    println!("log: {}", done.value["log"]); // both entries
    Ok(())
}
```

Swap `InMemorySaver` for `SqliteSaver::from_path("checkpoints.db")` from `warpra-checkpoint-sqlite` and
the paused thread survives a restart.

### Try the examples

All of them run offline with scripted models, so you need no API key:

```bash
git clone https://github.com/Liceron/Warpra.git warpra && cd warpra
cargo run -p warpra --example chatbot                 # agent and tool loop, token streaming
cargo run -p warpra --example human_approval          # interrupt, resume and goto
cargo run -p warpra-prebuilt --example react_agent    # ReAct agent, SQLite checkpoints, approval
```

### Run the server with Docker

```bash
cd deploy/warpra
cp .env.example .env     # set WARPRA_API_KEYS and POSTGRES_PASSWORD
docker compose up -d --build
```

This starts `warpra-server` with Postgres and one example agent, on `127.0.0.1:8123` only:

```bash
curl -X POST http://127.0.0.1:8123/runs/wait \
  -H 'Content-Type: application/json' -H 'x-api-key: <one of WARPRA_API_KEYS>' \
  -d '{"assistant_id": "agent", "input": {"messages": [{"role": "user", "content": "Hello"}]}}'
```

Put a TLS reverse proxy in front of it for public access. To serve graphs written in Rust, build your
own binary on the `warpra-server` library and register them with `Server::builder().graph(..)`.

## What's inside

| Area | Highlights |
|---|---|
| **Engine** | `StateGraph` with typed or JSON state, reducers, conditional edges, `Send` fan-out, `Command` routing, subgraphs, retries, timeouts, caching, error-handler nodes, functional API |
| **Human in the loop** | `ctx.interrupt(..)` anywhere in a node, resume by value or by interrupt id, static breakpoints before and after nodes |
| **Persistence** | Checkpoints per thread with history, replay, fork and `update_state`; in-memory, SQLite and Postgres savers; long-term store with vector search and TTL |
| **Streaming** | `values`, `updates`, `messages`, `custom`, `tools`, `checkpoints`, `tasks` and `debug` modes, several at once, with subgraph namespaces |
| **Prebuilt** | ReAct agent with structured output and hooks, `ToolNode` with parallel tool calls and approval interrupts, `tools_condition`, `ValidationNode` |
| **Server** | Assistants, threads, runs, crons and store over REST and SSE; resumable streams; webhooks; API-key auth; worker pools with leases; SIGTERM drain; multiple replicas on Postgres; works with the official Python client |
| **Models** | OpenAI and OpenAI-compatible APIs, Anthropic, Google Gemini and Vertex AI, Cohere, Amazon Bedrock and Ollama for declarative agents |

## Repository layout

```
warpra/
  crates/
    warpra/                      the engine: graphs, channels, checkpoints, interrupts, streaming, store
    warpra-checkpoint-sqlite/    SQLite checkpoint saver and store
    warpra-checkpoint-postgres/  Postgres checkpoint saver and store
    warpra-prebuilt/             ReAct agent, ToolNode, tools_condition, ValidationNode
    warpra-server/               HTTP server and the `warpra-server` binary
  site/                          the website and documentation (Astro)
crates/                          shared Nexura libraries: core types, models, tools, MCP, agents
deploy/                          Dockerfile and compose setup
```

## Configuration

The server reads an optional `warpra.json` and `WARPRA_*` environment variables. The most used:

| Variable | Default | Purpose |
|---|---|---|
| `WARPRA_HOST`, `WARPRA_PORT` | `127.0.0.1`, `8000` | Listen address |
| `WARPRA_API_KEYS` | none | Comma-separated API keys, at least 24 characters each |
| `DATABASE_URI` | in memory | `sqlite:` or `postgres://` URL for persistence |
| `WARPRA_CONFIG` | `./warpra.json` | Config file with graphs, agents, TTLs and CORS |

The full list is in the [configuration reference](https://warpra.liceron.in/docs/server/configuration/).

## Development

```bash
cargo test -p warpra -p warpra-prebuilt -p warpra-checkpoint-sqlite -p warpra-server
cargo clippy --workspace --all-targets -- -D warnings
NEXURA_TEST_POSTGRES_URL=postgres://... cargo test -p warpra-checkpoint-postgres -p warpra-server -- --ignored
(cd warpra/site && npm ci && npm run dev)     # website and docs on :4321
```

Build commands use `CARGO_BUILD_JOBS` if you want to limit memory use on small machines.

## Status

Warpra is **pre-release**. The engine, savers, prebuilt agent and server are tested, but there are no
release packages yet and APIs may still change. Model providers are tested against local mocks; try them
with your own accounts before relying on them. See
[Status and roadmap](https://warpra.liceron.in/docs/project/status/).

## Security

The server binds to `127.0.0.1` by default and requires API keys when auth is on. Webhooks are signed
and cannot reach private, loopback or metadata addresses. Checkpoints are stored as JSON; pickled data
is refused.

Please report vulnerabilities privately through GitHub's **Report a vulnerability** button on the
Security tab of this repository, not in public issues.

## Contributing

Issues and pull requests are welcome. For larger changes, open an issue first to agree on the
approach. Please run the tests and `cargo clippy` before sending a pull request.

## License

Warpra is licensed under the [Apache License 2.0](LICENSE). Third-party material included in this
repository is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Made by [Liceron](https://liceron.in).
