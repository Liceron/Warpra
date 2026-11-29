use base64::Engine;
use nexura_core::{NexuraError, Result};
use serde_json::Value;

/// Typed serializer for checkpoint values: `dumps_typed` returns a type tag and bytes.
pub trait Serde: Send + Sync {
    /// Serialize a value.
    fn dumps_typed(&self, v: &Value) -> Result<(String, Vec<u8>)>;
    /// Deserialize a value.
    fn loads_typed(&self, tag: &str, bytes: &[u8]) -> Result<Value>;
}

/// JSON serializer with the tags `"null"`, `"bytes"` and `"json"`.
///
/// A raw-bytes value is represented as `{"$bytes": "<base64>"}` and stored with the `"bytes"` tag.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonSerde;

impl Serde for JsonSerde {
    fn dumps_typed(&self, v: &Value) -> Result<(String, Vec<u8>)> {
        if v.is_null() {
            return Ok(("null".into(), Vec::new()));
        }
        if let Some(o) = v.as_object() {
            if o.len() == 1 {
                if let Some(Value::String(b)) = o.get("$bytes") {
                    let raw = base64::engine::general_purpose::STANDARD
                        .decode(b)
                        .map_err(|e| NexuraError::Serialization(format!("invalid $bytes payload: {e}")))?;
                    return Ok(("bytes".into(), raw));
                }
            }
        }
        let bytes = serde_json::to_vec(v).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        Ok(("json".into(), bytes))
    }

    fn loads_typed(&self, tag: &str, bytes: &[u8]) -> Result<Value> {
        match tag {
            "null" => Ok(Value::Null),
            "bytes" | "bytearray" => Ok(serde_json::json!({"$bytes": base64::engine::general_purpose::STANDARD.encode(bytes)})),
            "json" => serde_json::from_slice(bytes).map_err(|e| NexuraError::Serialization(e.to_string())),
            other => Err(NexuraError::Serialization(format!("unsupported serialization type tag '{other}'"))),
        }
    }
}

/// Serializer for opening databases written by Python LangGraph.
///
/// Writes exactly like [`JsonSerde`] (tags `"null"`, `"bytes"`, `"json"`), so a Python reader can still
/// open Rust-written threads. Reads every tag Python's `JsonPlusSerializer` produces: `"null"`,
/// `"empty"`, `"bytes"`, `"bytearray"`, `"json"` (legacy), and `"msgpack"` decoded by
/// [`super::msgpack`] (see that module for the JSON shapes). `"pickle"` is refused with an error.
#[derive(Debug, Clone, Copy, Default)]
pub struct PythonCompatSerde;

impl Serde for PythonCompatSerde {
    fn dumps_typed(&self, v: &Value) -> Result<(String, Vec<u8>)> {
        JsonSerde.dumps_typed(v)
    }

    fn loads_typed(&self, tag: &str, bytes: &[u8]) -> Result<Value> {
        super::msgpack::loads_typed(tag, bytes)
    }
}
