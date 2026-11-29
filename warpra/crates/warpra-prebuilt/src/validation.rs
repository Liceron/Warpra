//! [`ValidationNode`]: validates tool-call arguments against JSON schemas without running tools.

use std::sync::Arc;

use async_trait::async_trait;
use futures::future::join_all;
use indexmap::IndexMap;
use nexura_core::{Message, Tool, ToolCall, ToolResult};
use warpra::{Node, NodeCtx, NodeError, NodeOutput};
use serde_json::{json, Value};

use crate::schema;
use crate::tool_node::call_from_value;

/// Builds the error message for a failed validation: `(errors, call, schema)`.
pub type FormatError = Arc<dyn Fn(&[String], &ToolCall, &Value) -> String + Send + Sync>;

/// Validates the tool calls of the last assistant message against schemas (usually tool
/// parameter schemas) and answers each call with a tool message: the validated arguments as JSON on
/// success, or an error message (`is_error = true`) listing the violations. Typical use is a
/// structured-output retry loop: model -> validation -> back to the model while any message is an error.
pub struct ValidationNode {
    schemas: IndexMap<String, Value>,
    format_error: FormatError,
    messages_key: String,
}

impl ValidationNode {
    /// Validate against `(tool name, JSON schema)` pairs.
    pub fn new(schemas: Vec<(String, Value)>) -> Self {
        ValidationNode {
            schemas: schemas.into_iter().collect(),
            format_error: Arc::new(|errs, _call, _schema| format!("{} validation error(s): {}\n\nRespond after fixing all validation errors.", errs.len(), errs.join("; "))),
            messages_key: "messages".into(),
        }
    }
    /// Validate against the parameter schemas of `tools`.
    pub fn from_tools(tools: &[Arc<dyn Tool>]) -> Self {
        Self::new(tools.iter().map(|t| (t.name(), t.spec().parameters)).collect())
    }
    /// Customise the error message.
    pub fn format_error(mut self, f: impl Fn(&[String], &ToolCall, &Value) -> String + Send + Sync + 'static) -> Self {
        self.format_error = Arc::new(f);
        self
    }
    /// State key holding the messages (default `messages`).
    pub fn messages_key(mut self, key: impl Into<String>) -> Self {
        self.messages_key = key.into();
        self
    }

    fn validate_call(&self, call: &ToolCall) -> Message {
        let (content, is_error) = match self.schemas.get(&call.name) {
            None => (format!("Unrecognized tool name: {}. Available tools: [{}]", call.name, self.schemas.keys().cloned().collect::<Vec<_>>().join(", ")), true),
            Some(s) => {
                let errs = schema::validate(s, &call.arguments);
                if errs.is_empty() {
                    (call.arguments.to_string(), false)
                } else {
                    ((self.format_error)(&errs, call, s), true)
                }
            }
        };
        Message::tool(&ToolResult { tool_call_id: call.id.clone(), name: call.name.clone(), content, is_error })
    }

    /// Validate the calls of the last message of `messages` (must be an assistant message).
    pub fn validate_messages(&self, messages: &[Value]) -> Result<Vec<Message>, NodeError> {
        let last = messages.last().ok_or_else(|| NodeError::validation("No message found in input"))?;
        if last.get("role").and_then(Value::as_str) != Some("assistant") {
            return Err(NodeError::validation("Last message is not an AIMessage"));
        }
        let calls: Vec<ToolCall> = last.get("tool_calls").and_then(Value::as_array).into_iter().flatten().map(call_from_value).collect::<Result<_, _>>()?;
        Ok(calls.iter().map(|c| self.validate_call(c)).collect())
    }
}

#[async_trait]
impl Node for ValidationNode {
    async fn call(&self, input: Value, _ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        let (messages, list_input) = match &input {
            Value::Array(a) => (a.clone(), true),
            Value::Object(o) => (o.get(&self.messages_key).and_then(Value::as_array).cloned().ok_or_else(|| NodeError::validation("No message found in input"))?, false),
            _ => return Err(NodeError::validation("No message found in input")),
        };
        // Validation is CPU-only; join_all keeps the "per call, in parallel" shape of the spec.
        let out = join_all(self.validate_messages(&messages)?.into_iter().map(|m| async move { serde_json::to_value(m) })).await;
        let msgs: Vec<Value> = out.into_iter().collect::<Result<_, _>>()?;
        Ok(NodeOutput::Update(if list_input { Value::Array(msgs) } else { json!({ self.messages_key.clone(): msgs }) }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{FnTool, ToolOutput, ToolSpec};

    fn node() -> ValidationNode {
        let t: Arc<dyn Tool> = Arc::new(FnTool::new(
            ToolSpec::new("person", "p", json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]})),
            |_, _| async move { Ok(ToolOutput::text("")) },
        ));
        ValidationNode::from_tools(&[t])
    }

    #[test]
    fn valid_and_invalid_calls() {
        let ai = json!({"role": "assistant", "tool_calls": [
            {"id": "1", "name": "person", "arguments": {"name": "Ann", "age": 3}},
            {"id": "2", "name": "person", "arguments": {"name": 5}},
            {"id": "3", "name": "ghost", "arguments": {}}
        ]});
        let out = node().validate_messages(&[json!({"role": "user", "content": "x"}), ai]).unwrap();
        assert_eq!(out.len(), 3);
        assert!(!out[0].is_error);
        assert!(out[0].content.as_deref().unwrap().contains("\"Ann\""));
        assert!(out[1].is_error);
        let c = out[1].content.as_deref().unwrap();
        assert!(c.contains("/name: expected string") && c.contains("missing required property 'age'") && c.ends_with("Respond after fixing all validation errors."), "{c}");
        assert_eq!(out[1].tool_call_id.as_deref(), Some("2"));
        assert!(out[2].is_error && out[2].content.as_deref().unwrap().contains("Unrecognized tool name: ghost"));
    }

    #[test]
    fn last_message_must_be_assistant_and_format_is_customisable() {
        let err = node().validate_messages(&[json!({"role": "user", "content": "x"})]).unwrap_err();
        assert_eq!(err.to_string(), "Last message is not an AIMessage");
        let n = node().format_error(|errs, call, _| format!("{}:{}", call.name, errs.len()));
        let out = n.validate_messages(&[json!({"role": "assistant", "tool_calls": [{"id": "1", "name": "person", "arguments": {}}]})]).unwrap();
        assert_eq!(out[0].content.as_deref(), Some("person:2"));
    }
}
