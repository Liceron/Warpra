//! Model Context Protocol client and server (stdio and streamable HTTP).
//!
//! * [`McpClient`] negotiates the stateless 2026-07-28 revision and falls back to the `initialize`
//!   handshake (2025-11-25 .. 2024-11-05); [`McpToolset`] adapts remote tools into `Arc<dyn nexura_core::Tool>`.
//! * [`McpServer`] exposes nexura-core tools, resources and prompts over stdio, an in-memory duplex
//!   ([`duplex_pair`]) or Streamable HTTP ([`McpServer::router`]).
//! * Transports: [`StdioTransport`], [`StreamableHttpTransport`], [`StreamTransport`].
//!
//! See the crate README for examples and the list of unimplemented features.
#![warn(missing_docs)]

pub mod client;
pub mod error;
pub mod headers;
pub mod http_client;
pub mod jsonrpc;
pub mod peer;
pub mod server;
pub mod server_http;
pub mod stdio;
pub mod toolset;
pub mod transport;
pub mod types;

pub use client::*;
pub use error::{McpError, McpResult};
pub use http_client::{HttpClientConfig, StreamableHttpTransport};
pub use peer::RequestOptions;
pub use server::*;
pub use server_http::*;
pub use stdio::{StdioConfig, StdioTransport};
pub use toolset::*;
pub use transport::*;
pub use types::*;
