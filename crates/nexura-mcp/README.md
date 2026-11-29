# nexura-mcp

A from-scratch [Model Context Protocol](https://modelcontextprotocol.io/specification) client and server for the
Nexura Rust workspace. It speaks both protocol eras:

* **Modern, stateless `2026-07-28`**: no handshake, `server/discover`, a `_meta` envelope on every request,
  `resultType` / `ttlMs` / `cacheScope`, multi-round-trip `inputRequests`, request-metadata HTTP headers.
* **Handshake revisions `2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`**: `initialize` /
  `notifications/initialized`, sessions (`Mcp-Session-Id`), `MCP-Protocol-Version`.

The client prefers the modern era and falls back; the server serves whichever era the request belongs to.

## What is in the crate

| Module | Contents |
| --- | --- |
| `jsonrpc` | request / notification / response / error types, `RequestId`, standard + MCP error codes, message classifier |
| `types` | initialize, capabilities, tools (pagination, content blocks `text/image/audio/resource_link/resource`, `structuredContent`, `isError`), resources + templates, prompts, logging levels, completion, sampling, elicitation, roots, progress |
| `transport` | `McpTransport` trait, newline-delimited `StreamTransport` over any `AsyncRead`/`AsyncWrite`, `duplex_pair()` (in-memory, built on `tokio::io::duplex`) |
| `stdio` | `StdioTransport`: spawn a child with args/env/cwd, allowlist + inline-code + env checks, bounded stderr tail, graceful shutdown (close stdin, grace period, kill) |
| `http_client` | `StreamableHttpTransport` over `nexura_core::http::HttpTransport`: JSON or SSE replies, `Mcp-Session-Id`, `MCP-Protocol-Version`, metadata headers, `DELETE` on close, optional `GET` notification stream, no redirects, bearer auth |
| `client` | `McpClient`: negotiation, tools / resources / prompts / completion / logging, timeouts, cancellation, progress, tool-replacement digests, `ClientHandler` hooks for sampling / elicitation / roots |
| `toolset` | `McpToolset`: remote tools as `Arc<dyn nexura_core::Tool>` |
| `server` | `McpServer`: nexura-core tools, `ResourceProvider`, `PromptProvider`, `CompletionProvider`; stdio / duplex serving; server-to-client requests |
| `server_http` | `McpServer::router()` (axum), `serve_http` / `serve_http_loopback` |
| `headers` | `Mcp-Method`, `Mcp-Name`, `Mcp-Param-*` encode / decode / validation |

## Example: serve a tool over stdio and HTTP

```rust,no_run
use std::sync::Arc;
use nexura_core::{FnTool, ToolOutput, ToolSpec};
use nexura_mcp::{McpServer, ServerConfig};
use serde_json::json;

# async fn run() -> nexura_mcp::McpResult<()> {
let server = McpServer::new(ServerConfig::new("demo", "1.0.0"));
server.add_tool(Arc::new(FnTool::new(
    ToolSpec::new("echo", "Echo text", json!({"type":"object","properties":{"text":{"type":"string"}}})),
    |args, _ctx| async move { Ok(ToolOutput::text(args["text"].as_str().unwrap_or_default())) },
)))?;

// Streamable HTTP on 127.0.0.1 (a non-loopback address is refused unless opted in):
let http = server.serve_http_loopback(8080).await?;
// ... or mount `server.router()` into your own axum app, or serve stdio:
// server.serve_stdio().await?;
http.shutdown().await;
# Ok(()) }
```

## Example: use a remote server's tools in an agent

```rust,no_run
use nexura_mcp::{ClientConfig, HttpClientConfig, McpToolset, ToolsetConfig};

# async fn run() -> nexura_mcp::McpResult<()> {
let toolset = McpToolset::http(
    HttpClientConfig::new("https://example.com/mcp").bearer("token-from-your-secret-store"),
    ClientConfig::default(),
    ToolsetConfig { prefix: Some("docs".into()), ..Default::default() },
).await?;
let tools = toolset.tools().await?; // Vec<Arc<dyn nexura_core::Tool>>
# let _ = tools; Ok(()) }
```

Stdio: `McpToolset::stdio(StdioConfig::new("npx").args(["-y", "@modelcontextprotocol/server-filesystem", "/data"]), ..)`.
In-process (tests): `duplex_pair()` plus `McpServer::serve_transport` and `McpClient::connect`.

## Behaviour worth knowing

* **Negotiation** (port of the Python SDK): `server/discover` probe; `-32022` retries once with a mutual modern version or falls
  back to `initialize`; legacy `-32601/-32602`, HTTP 400/404/405 without a modern JSON-RPC error body, or (stream transports)
  silence within `discover_timeout` mean a legacy server. The probe and `initialize` are never cancelled with a notification.
* **Errors**: unknown tool / bad arguments are JSON-RPC `-32602`; anything a tool does while running (including a `nexura_core`
  error or a tool that requires approval) is an `isError` result. HTTP errors carry the status code only (no URL, headers or body).
* **Cancellation**: a timeout or cancelled token sends `notifications/cancelled` (stream transports and handshake HTTP). Over
  2026-07-28 HTTP closing the response stream is the cancellation signal, so no notification is sent and a dropped request fires
  the tool's token. On handshake HTTP sessions the router honours `notifications/cancelled` (empty `202` for the cancelled POST)
  and does NOT treat a disconnect as cancellation (2025-06-18: disconnection SHOULD NOT be read as cancellation). The server
  fires `ToolContext.exec.cancel`, gives the tool 500 ms to stop, aborts it, and writes no response. On stdin EOF a stdio server
  finishes accepted requests and writes their replies before stopping.
* **Batches**: accepted by the server only before negotiation or under 2025-03-26 / 2024-11-05 (never with `initialize` inside);
  the client accepts array replies.
* **Server HTTP**: `Origin` must be allow-listed when present (403), optional constant-time bearer check (401), body limit (413),
  LRU + TTL sessions, `GET` SSE stream for list-changed / resource-updated / log notifications on handshake sessions,
  `DELETE` ends a session, 2026-07-28 header/body mirroring checked (`400` / `-32020`).
* **Secrets**: `HttpClientConfig`, `HttpServerOptions` and `StdioConfig` have redacting `Debug` impls.

## Verified vs not verified

Verified by the test suite (`cargo test -p nexura-mcp`): JSON-RPC classification; framing over duplex streams; negotiation in all
paths (modern, `-32022` fallback and retry, `-32601`, HTTP 404/405/400, stdio silence with paused time, pinned versions, mismatch);
pagination in both eras; tools / resources / templates / prompts / completion / logging / subscriptions; list-changed push;
cancellation and timeout reaching the server tool; sampling / elicitation / roots in both directions; multi-round-trip input;
tool-replacement detection; Streamable HTTP client against scripted responses (JSON, SSE, CRLF SSE, batch replies, session id,
version headers, DELETE, redirects, 404 session expiry, SSE server requests, GET stream); the axum router via `oneshot` and a
real client through an in-process `HttpTransport` (both eras, header mirroring consistency, auth, origin, limits, sessions);
toolset adaptation. One `#[ignore]` test spawns `cat` (`cargo test -p nexura-mcp -- --ignored`).

Not verified against third-party servers or SDKs, and no real network or real child MCP server was used.

## Divergences from the Python SDK

Unknown tool/prompt is `-32602` in both eras (Python legacy: `-32601`; spec says `-32602`); resource not found is `-32002` (Python
`-32602`); prompt handler errors are `-32603` (Python `-32000`); `ping` is accepted in the modern era; client requests run
concurrently (Python serializes them); approval policy is `Never | Always | Tools(set)` (no predicate / "writes"); explicit JSON
nulls are not tolerated the way Python's `_present` does; the stdio allowlist is the same by default but `allow_any_command()` exists.

## Not implemented

* Legacy HTTP+SSE (2024-11-05) transport fallback (the Python SDK does not implement it either).
* 2026-07-28 `subscriptions/listen` streams and server-side multi-round-trip (`input_required`) results; the client side of
  multi-round-trip is implemented.
* SSE resumption (`Last-Event-ID`) and request-scoped SSE responses from the server (replies are always `application/json`).
* Automatic re-initialization after HTTP session expiry (the caller reconnects).
* JSON Schema validation of tool arguments or `outputSchema` (tools validate their own input).
* OAuth / authorization-server flows and `mcp/auth.py` issuer checks (bearer headers only).
* `DestinationPolicy` on the HTTP client, `register_module` / module tools, agents or teams exposed as tools (`AgentMCPServer`).
* Server-to-client requests only work on stream transports (`ServerConnection`); tools cannot emit progress; the GET listen stream
  is bounded by the HTTP timeout, does not reconnect and is not started by `McpToolset::http`; stdio shutdown skips SIGTERM;
  unknown content block types lose their data; modern stream sessions still receive unsolicited `list_changed`.
* Roots-aware servers beyond `ServerConnection::list_roots`; tasks; `notifications/roots/list_changed` handling.
