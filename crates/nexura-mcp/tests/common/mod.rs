#![allow(dead_code)]
//! Shared helpers for the integration tests.

use std::sync::Arc;
use std::time::Duration;

use nexura_core::{DynTool, FnTool, ToolOutput, ToolSpec};
use nexura_mcp::*;
use serde_json::{json, Value};

pub fn echo_tool() -> DynTool {
    Arc::new(FnTool::new(
        ToolSpec::new("echo", "Echo text", json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]})),
        |args, _ctx| async move { Ok(ToolOutput::text(args["text"].as_str().unwrap_or("").to_string())) },
    ))
}

pub fn weather_tool() -> DynTool {
    Arc::new(FnTool::new(ToolSpec::new("weather", "Weather", json!({"type":"object"})), |_a, _c| async move { Ok(ToolOutput::json(json!({"temp": 22, "unit": "C"}))) }))
}

pub fn server_with_tools(cfg: ServerConfig) -> McpServer {
    let s = McpServer::new(cfg);
    s.add_tool(echo_tool()).unwrap();
    s.add_tool(weather_tool()).unwrap();
    s
}

pub fn handshake_only(name: &str) -> ServerConfig {
    let mut c = ServerConfig::new(name, "1.0.0");
    c.protocol_versions = HANDSHAKE_PROTOCOL_VERSIONS.iter().map(|s| s.to_string()).collect();
    c
}

pub async fn connect_duplex(server: &McpServer, cfg: ClientConfig) -> (McpClient, ServerConnection) {
    let (c, s) = duplex_pair();
    let conn = server.serve_transport(s);
    let client = McpClient::connect(c, cfg).await.unwrap();
    (client, conn)
}

pub fn fast_config() -> ClientConfig {
    ClientConfig { request_timeout: Duration::from_secs(5), discover_timeout: Duration::from_secs(1), ..ClientConfig::default() }
}

/// A scripted raw peer on the server side of a duplex pair: `script` maps each incoming message to the
/// messages to send back. Returns the client-side transport and a log of everything received.
pub fn scripted_server<F>(mut script: F) -> (Arc<StreamTransport>, Arc<parking_lot::Mutex<Vec<Value>>>)
where
    F: FnMut(&Value) -> Vec<Value> + Send + 'static,
{
    let (c, s) = duplex_pair();
    let log = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let l = log.clone();
    tokio::spawn(async move {
        while let Ok(Some(Inbound::Message(m))) = s.recv().await {
            l.lock().push(m.clone());
            for out in script(&m) {
                if s.send(out).await.is_err() {
                    return;
                }
            }
        }
    });
    (c, log)
}

pub fn ok(m: &Value, result: Value) -> Value {
    json!({"jsonrpc":"2.0","id":m["id"],"result":result})
}

pub fn err(m: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":m["id"],"error":{"code":code,"message":message}})
}

pub fn init_result(version: &str) -> Value {
    json!({"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "0"}})
}

use axum::body::Body;
use axum::Router;
use futures::StreamExt;
use nexura_core::http::{HttpRequest, HttpResponse, HttpTransport};
use tower::ServiceExt;

/// An `HttpTransport` that feeds requests into an axum `Router` in-process: a real Streamable HTTP
/// round trip with no sockets.
pub struct RouterTransport {
    pub router: Router,
}

#[async_trait::async_trait]
impl HttpTransport for RouterTransport {
    async fn send(&self, req: HttpRequest) -> nexura_core::Result<HttpResponse> {
        let mut b = axum::http::Request::builder().method(req.method.as_str()).uri(&req.url);
        for (k, v) in &req.headers {
            b = b.header(k, v);
        }
        let request = b.body(Body::from(req.body.clone().unwrap_or_default())).map_err(|e| nexura_core::NexuraError::Http(e.to_string()))?;
        let resp = self.router.clone().oneshot(request).await.unwrap_or_else(|e| match e {});
        let status = resp.status().as_u16();
        let headers = resp.headers().iter().map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string())).collect();
        let body = resp.into_body().into_data_stream().map(|r| r.map_err(|e| nexura_core::NexuraError::Http(e.to_string())));
        Ok(HttpResponse { status, headers, body: Box::pin(body) })
    }
}

pub fn router_http(server: &McpServer) -> nexura_core::http::DynTransport {
    Arc::new(RouterTransport { router: server.router() })
}

pub const URL: &str = "http://localhost/mcp";
