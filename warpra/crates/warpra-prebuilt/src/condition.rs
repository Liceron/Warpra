use warpra::END;
use serde_json::Value;

/// Error of [`tools_condition_with_key`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConditionError {
    /// The state held no messages under the key.
    NoMessages(String),
}

impl std::fmt::Display for ConditionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConditionError::NoMessages(s) => write!(f, "No messages found in input state to tool_edge: {s}"),
        }
    }
}

impl std::error::Error for ConditionError {}

/// Router for `add_conditional_edges("agent", ...)`: `"tools"` when the last message has tool
/// calls, else `"__end__"`. `state` is a messages list or an object with the messages under `key`.
pub fn tools_condition_with_key(state: &Value, key: &str) -> Result<&'static str, ConditionError> {
    let last = match state {
        Value::Array(a) => a.last(),
        Value::Object(o) => o.get(key).and_then(Value::as_array).and_then(|a| a.last()),
        _ => None,
    }
    .ok_or_else(|| ConditionError::NoMessages(state.to_string()))?;
    let has_calls = last.get("tool_calls").and_then(Value::as_array).is_some_and(|c| !c.is_empty());
    Ok(if has_calls { "tools" } else { END })
}

/// [`tools_condition_with_key`] with the `messages` key. A router cannot fail inside the graph, so
/// a state without messages routes to `"__end__"` here; call [`tools_condition_with_key`] to get the error.
pub fn tools_condition(state: &Value) -> &'static str {
    tools_condition_with_key(state, "messages").unwrap_or(END)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn routes_on_tool_calls() {
        let with = json!({"messages": [{"role": "assistant", "tool_calls": [{"id": "1", "name": "t", "arguments": {}}]}]});
        let without = json!({"messages": [{"role": "assistant", "content": "hi"}]});
        assert_eq!(tools_condition(&with), "tools");
        assert_eq!(tools_condition(&without), "__end__");
        assert_eq!(tools_condition(&json!([{"role": "assistant", "tool_calls": [{"id": "1"}]}])), "tools");
        assert_eq!(tools_condition_with_key(&json!({"msgs": [{"tool_calls": []}]}), "msgs"), Ok("__end__"));
        assert!(tools_condition_with_key(&json!({}), "messages").unwrap_err().to_string().contains("No messages found"));
        assert_eq!(tools_condition(&json!({})), "__end__");
    }
}
