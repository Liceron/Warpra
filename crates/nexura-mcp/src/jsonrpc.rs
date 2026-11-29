//! JSON-RPC 2.0 message types.
//!
//! <https://www.jsonrpc.org/specification>; MCP reserves `-32000..-32099`
//! (<https://modelcontextprotocol.io/specification/2025-06-18/basic>).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard and MCP error codes.
pub mod codes {
    /// Invalid JSON was received.
    pub const PARSE_ERROR: i64 = -32700;
    /// The JSON sent is not a valid request object.
    pub const INVALID_REQUEST: i64 = -32600;
    /// The method does not exist.
    pub const METHOD_NOT_FOUND: i64 = -32601;
    /// Invalid method parameters (also: unknown tool or prompt name).
    pub const INVALID_PARAMS: i64 = -32602;
    /// Internal JSON-RPC error.
    pub const INTERNAL_ERROR: i64 = -32603;
    /// Generic server error (legacy revisions).
    pub const SERVER_ERROR: i64 = -32000;
    /// Resource not found (MCP resources spec).
    pub const RESOURCE_NOT_FOUND: i64 = -32002;
    /// 2026-07-28: HTTP headers do not match the body.
    pub const HEADER_MISMATCH: i64 = -32020;
    /// 2026-07-28: a required client capability is missing.
    pub const MISSING_REQUIRED_CLIENT_CAPABILITY: i64 = -32021;
    /// 2026-07-28: unsupported protocol version (data `{supported, requested}`).
    pub const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;
    /// Codes a modern (2026-07-28) peer answers with; their presence proves a modern server.
    pub const MODERN_ERROR_CODES: [i64; 3] = [HEADER_MISMATCH, MISSING_REQUIRED_CLIENT_CAPABILITY, UNSUPPORTED_PROTOCOL_VERSION];
}

/// A request id: string or integer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    /// Integer id (what this crate generates).
    Number(i64),
    /// String id.
    String(String),
}

impl RequestId {
    /// The id as a JSON value.
    pub fn to_value(&self) -> Value {
        match self {
            RequestId::Number(n) => json!(n),
            RequestId::String(s) => json!(s),
        }
    }

    /// Parse an id from a JSON value (string or integer only).
    pub fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::Number(n) => n.as_i64().map(RequestId::Number),
            Value::String(s) => Some(RequestId::String(s.clone())),
            _ => None,
        }
    }
}

impl std::fmt::Display for RequestId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RequestId::Number(n) => write!(f, "{n}"),
            RequestId::String(s) => write!(f, "{s}"),
        }
    }
}

/// The `error` member of a response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    /// Error code, see [`codes`].
    pub code: i64,
    /// Short description.
    pub message: String,
    /// Optional structured detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcError {
    /// New error without data.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), data: None }
    }

    /// Attach data.
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    /// `-32602`.
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(codes::INVALID_PARAMS, message)
    }

    /// `-32601`.
    pub fn method_not_found(method: &str) -> Self {
        Self::new(codes::METHOD_NOT_FOUND, format!("Method '{method}' not found."))
    }

    /// `-32603` with no internal detail.
    pub fn internal() -> Self {
        Self::new(codes::INTERNAL_ERROR, "Internal error")
    }
}

/// A request (has an id, expects a response).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Correlates the response.
    pub id: RequestId,
    /// Method name.
    pub method: String,
    /// Parameters (object).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// A notification (no id, no response).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Method name.
    pub method: String,
    /// Parameters (object).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// A response: exactly one of `result` or `error`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Id of the request answered (`null` when it could not be determined).
    pub id: Option<RequestId>,
    /// Success payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Failure payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// Build a request message.
pub fn request(id: &RequestId, method: &str, params: Option<Value>) -> Value {
    let mut v = json!({"jsonrpc": "2.0", "id": id.to_value(), "method": method});
    if let Some(p) = params {
        v["params"] = p;
    }
    v
}

/// Build a notification message.
pub fn notification(method: &str, params: Option<Value>) -> Value {
    let mut v = json!({"jsonrpc": "2.0", "method": method});
    if let Some(p) = params {
        v["params"] = p;
    }
    v
}

/// Build a success response.
pub fn response_ok(id: &RequestId, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id.to_value(), "result": result})
}

/// Build an error response (`id` is `null` when unknown).
pub fn response_err(id: Option<&RequestId>, error: &JsonRpcError) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id.map(RequestId::to_value).unwrap_or(Value::Null),
        "error": error,
    })
}

/// A classified incoming message.
#[derive(Debug, Clone, PartialEq)]
pub enum Incoming {
    /// Has `method` and `id`.
    Request {
        /// Request id.
        id: RequestId,
        /// Method.
        method: String,
        /// Params.
        params: Option<Value>,
    },
    /// Has `method`, no `id`.
    Notification {
        /// Method.
        method: String,
        /// Params.
        params: Option<Value>,
    },
    /// Has `result` or `error`.
    Response {
        /// Id (`None` for a `null` id).
        id: Option<RequestId>,
        /// Outcome.
        outcome: Result<Value, JsonRpcError>,
    },
}

/// Classify one JSON value as a request, notification or response.
///
/// Errors carry the response to send (`-32600`) when the shape is invalid.
pub fn classify(v: &Value) -> Result<Incoming, JsonRpcError> {
    let obj = v.as_object().ok_or_else(|| JsonRpcError::new(codes::INVALID_REQUEST, "Invalid Request: expected an object."))?;
    if let Some(method) = obj.get("method") {
        let method = method
            .as_str()
            .ok_or_else(|| JsonRpcError::new(codes::INVALID_REQUEST, "Invalid Request: method must be a string."))?
            .to_string();
        let params = obj.get("params").filter(|p| !p.is_null()).cloned();
        return match obj.get("id") {
            None | Some(Value::Null) => Ok(Incoming::Notification { method, params }),
            Some(raw) => match RequestId::from_value(raw) {
                Some(id) => Ok(Incoming::Request { id, method, params }),
                None => Err(JsonRpcError::new(codes::INVALID_REQUEST, "Invalid Request: id must be a string or integer.")),
            },
        };
    }
    let id = obj.get("id").and_then(RequestId::from_value);
    if let Some(err) = obj.get("error").filter(|e| !e.is_null()) {
        let e: JsonRpcError = serde_json::from_value(err.clone())
            .unwrap_or_else(|_| JsonRpcError::new(codes::INTERNAL_ERROR, "Malformed error object from peer."));
        return Ok(Incoming::Response { id, outcome: Err(e) });
    }
    if let Some(result) = obj.get("result") {
        return Ok(Incoming::Response { id, outcome: Ok(result.clone()) });
    }
    Err(JsonRpcError::new(codes::INVALID_REQUEST, "Invalid Request: no method, result or error."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_variants() {
        let r = classify(&json!({"jsonrpc":"2.0","id":3,"method":"ping"})).unwrap();
        assert_eq!(r, Incoming::Request { id: RequestId::Number(3), method: "ping".into(), params: None });
        let n = classify(&json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}})).unwrap();
        assert!(matches!(n, Incoming::Notification { .. }));
        let s = classify(&json!({"jsonrpc":"2.0","id":"a","result":{}})).unwrap();
        assert_eq!(s, Incoming::Response { id: Some(RequestId::String("a".into())), outcome: Ok(json!({})) });
        let e = classify(&json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"x"}})).unwrap();
        match e {
            Incoming::Response { id: None, outcome: Err(err) } => assert_eq!(err.code, codes::PARSE_ERROR),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn classify_rejects_garbage() {
        assert_eq!(classify(&json!(5)).unwrap_err().code, codes::INVALID_REQUEST);
        assert_eq!(classify(&json!({"id":1})).unwrap_err().code, codes::INVALID_REQUEST);
        assert_eq!(classify(&json!({"method":"x","id":1.5})).unwrap_err().code, codes::INVALID_REQUEST);
    }

    #[test]
    fn builders_shape() {
        let id = RequestId::Number(7);
        assert_eq!(request(&id, "a", Some(json!({"x":1}))), json!({"jsonrpc":"2.0","id":7,"method":"a","params":{"x":1}}));
        assert_eq!(notification("n", None), json!({"jsonrpc":"2.0","method":"n"}));
        assert_eq!(response_err(None, &JsonRpcError::internal())["id"], Value::Null);
        assert_eq!(response_ok(&id, json!({}))["result"], json!({}));
        assert_eq!(JsonRpcError::invalid_params("x").code, -32602);
    }
}
