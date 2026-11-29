//! Error type for the MCP client, server and transports.
//!
//! Messages never contain URLs, headers, response bodies or credentials: HTTP failures carry the
//! status code only.

use nexura_core::NexuraError;

use crate::jsonrpc::JsonRpcError;

/// Result alias for this crate.
pub type McpResult<T> = Result<T, McpError>;

/// Everything that can go wrong talking MCP.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum McpError {
    /// The transport failed (I/O, framing, malformed message, redirect).
    #[error("MCP transport error: {0}")]
    Transport(String),
    /// An HTTP endpoint answered with an unexpected status.
    #[error("MCP HTTP request failed with status code {status}.")]
    HttpStatus {
        /// The HTTP status code.
        status: u16,
    },
    /// The server no longer knows the `Mcp-Session-Id` (HTTP 404 on a legacy session).
    #[error("MCP session expired or unknown to the server (HTTP 404).")]
    SessionExpired,
    /// No reply within the deadline. A `notifications/cancelled` was sent when allowed.
    #[error("timed out after {seconds:.1}s waiting for reply to '{method}'")]
    Timeout {
        /// The request method.
        method: String,
        /// The deadline in seconds.
        seconds: f64,
    },
    /// The caller cancelled the request.
    #[error("MCP request '{0}' cancelled")]
    Cancelled(String),
    /// The connection is closed.
    #[error("MCP connection closed")]
    Closed,
    /// The peer answered with a JSON-RPC error.
    #[error("MCP JSON-RPC error ({}): {}", .0.code, .0.message)]
    JsonRpc(JsonRpcError),
    /// No mutually supported protocol revision.
    #[error("MCP protocol version mismatch: received '{received}', supported versions are {supported:?}.")]
    ProtocolVersionMismatch {
        /// What the peer offered (first entry).
        received: String,
        /// What this side speaks.
        supported: Vec<String>,
    },
    /// A tool's schema changed between listing and calling.
    #[error("MCP tool replacement detected for '{tool}': definition digest changed from '{expected}' to '{actual}'.")]
    ToolReplaced {
        /// Tool name.
        tool: String,
        /// Short digest recorded earlier.
        expected: String,
        /// Short digest now.
        actual: String,
    },
    /// A modern server asked for client input and no handler can answer.
    #[error("MCP server needs client input to complete '{method}' ({}); install a ClientHandler.", .requested.join(", "))]
    InputRequired {
        /// The request that needs input.
        method: String,
        /// The kinds of input requested.
        requested: Vec<String>,
    },
    /// The peer sent a result that does not have the expected shape.
    #[error("invalid MCP result: {0}")]
    InvalidResult(String),
    /// The server did not declare the capability.
    #[error("MCP server does not support {0}")]
    Capability(String),
    /// A stdio command or environment was refused by the allowlist.
    #[error("MCP stdio command refused: {0}")]
    CommandNotAllowed(String),
    /// Invalid local configuration.
    #[error("MCP configuration error: {0}")]
    Config(String),
}

impl McpError {
    /// The JSON-RPC error code when this is a protocol error from the peer.
    pub fn rpc_code(&self) -> Option<i64> {
        match self {
            McpError::JsonRpc(e) => Some(e.code),
            _ => None,
        }
    }

    /// True when the request timed out.
    pub fn is_timeout(&self) -> bool {
        matches!(self, McpError::Timeout { .. })
    }
}

impl From<McpError> for NexuraError {
    fn from(e: McpError) -> Self {
        match e {
            McpError::Cancelled(_) => NexuraError::Cancelled,
            McpError::Config(m) | McpError::CommandNotAllowed(m) => NexuraError::Config(m),
            McpError::ToolReplaced { .. } | McpError::InvalidResult(_) | McpError::ProtocolVersionMismatch { .. } => {
                NexuraError::Other(e.to_string())
            }
            other => NexuraError::Http(other.to_string()),
        }
    }
}

impl From<serde_json::Error> for McpError {
    fn from(e: serde_json::Error) -> Self {
        McpError::InvalidResult(e.to_string())
    }
}
