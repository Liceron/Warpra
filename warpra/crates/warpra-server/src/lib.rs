//! # warpra-server
//!
//! An HTTP server for graphs built with `warpra`: assistants, threads, runs, crons and a key-value
//! store over REST and server-sent events, with persistence in memory, SQLite or Postgres.
//!
//! ```no_run
//! use warpra::{CompileOpts, NodeCtx, NodeError, StateGraph, START, END};
//! use warpra_server::{GraphContext, Server};
//! use serde_json::{json, Value};
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let server = Server::builder()
//!     .graph("echo", |ctx: GraphContext| async move {
//!         let mut g = StateGraph::new().last_value("text");
//!         g.add_node_fn("echo", |s: Value, _c: NodeCtx| async move {
//!             Ok::<Value, NodeError>(json!({"text": format!("{} echoed", s["text"].as_str().unwrap_or(""))}))
//!         })?;
//!         g.add_edge(START, "echo")?;
//!         g.add_edge("echo", END)?;
//!         g.compile(CompileOpts::new().checkpointer(ctx.checkpointer.clone()).store(ctx.store.clone()))
//!     })
//!     .graph_description("echo", "Echoes its input")
//!     .build()?;
//! server.serve().await?;
//! # Ok(())
//! # }
//! ```
//!
//! Module map: [`config`] (file + env), [`registry`] (graphs, declarative agents), [`api`] (routes),
//! [`model`] (wire structs), [`wire`] (message shapes), [`db`] (MetaStore + migrations), [`threads`]
//! (state helpers), [`auth`], [`sse`], [`error`], and the run machinery: [`runs`] (run requests,
//! cancellation, crons, the default [`RunComponentsFactory`]), [`queue`] (run store seam),
//! [`worker`] (worker pool and execution), [`broker`] (stream fan-out), [`events`] (stream modes),
//! [`cron`] (schedules and scheduler), [`webhook`] (delivery and SSRF policy).

#![warn(missing_docs)]

pub mod api;
pub mod auth;
pub mod broker;
pub mod config;
pub mod cron;
pub mod db;
pub mod error;
pub mod events;
pub mod model;
#[cfg(feature = "providers")]
pub mod providers;
pub mod queue;
pub mod registry;
pub mod runs;
pub mod server;
pub mod sse;
pub mod state;
pub mod threads;
pub mod util;
pub mod webhook;
pub mod wire;
pub mod worker;

pub use config::{env_from_map, process_env, ConfigError, EnvLookup, FileConfig, Settings};
pub use error::{ApiError, ApiResult};
pub use registry::{Access, AssistantView, GraphContext, GraphFactory, GraphRegistry, GraphSchemas};
pub use server::{run, shutdown_signal, App, RunComponentsFactory, Server, ServerBuilder, StartupError};
pub use state::{AppState, RunComponents};
pub use wire::WireMessages;

