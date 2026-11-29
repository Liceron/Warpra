//! Response mapping: Anthropic message JSON -> [`ModelResponse`].

use std::collections::HashSet;

use nexura_core::error::{NexuraError, Result};
use nexura_core::message::{Message, ModelResponse, ToolCall, Usage};
use serde_json::{json, Map, Value};

use crate::error::PROVIDER;
use crate::request::{SchemaMode, SchemaPlan, THINKING_KEY};

fn bad_response(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: PROVIDER.into(), message: msg.into() }
}

/// Map Anthropic `stop_reason` to the Nexura finish reason.
///
/// `end_turn`/`stop_sequence` -> `stop`, `tool_use` -> `tool_calls`, `max_tokens` and
/// `model_context_window_exceeded` -> `length`, `refusal` -> `refusal`, `pause_turn` ->
/// `pause_turn`; missing or unknown -> `stop`.
pub fn map_stop_reason(stop_reason: Option<&str>) -> String {
    match stop_reason {
        Some("tool_use") => "tool_calls",
        Some("max_tokens" | "model_context_window_exceeded") => "length",
        Some("refusal") => "refusal",
        Some("pause_turn") => "pause_turn",
        _ => "stop",
    }
    .to_string()
}

/// Anthropic `usage` as a Nexura [`Usage`].
///
/// Anthropic's `input_tokens` counts only tokens after the last cache breakpoint, so
/// `prompt_tokens` is `input + cache_creation + cache_read` (the full prompt, as OpenAI and
/// Gemini report it). `None` when no count is present.
pub fn usage_from_value(usage: &Value) -> Option<Usage> {
    let count = |k: &str| usage.get(k).and_then(Value::as_u64);
    let input = count("input_tokens");
    let output = count("output_tokens");
    let creation = count("cache_creation_input_tokens");
    let read = count("cache_read_input_tokens");
    if input.is_none() && output.is_none() && creation.is_none() && read.is_none() {
        return None;
    }
    let prompt = if input.is_some() || creation.is_some() || read.is_some() {
        Some(input.unwrap_or(0) + creation.unwrap_or(0) + read.unwrap_or(0))
    } else {
        None
    };
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: output,
        total_tokens: Some(prompt.unwrap_or(0) + output.unwrap_or(0)),
        is_complete: true,
        cached_prompt_tokens: read,
        cache_creation_input_tokens: creation,
        cache_read_input_tokens: read,
        reasoning_tokens: None,
    })
}

/// Parse a non-streaming `/v1/messages` response.
pub(crate) fn parse_response(data: &Value, plan: Option<&SchemaPlan>) -> Result<ModelResponse> {
    if data.get("type").and_then(Value::as_str) == Some("error") {
        let err = data.get("error");
        let t = err.and_then(|e| e.get("type")).and_then(Value::as_str).unwrap_or("unknown");
        let m = err.and_then(|e| e.get("message")).and_then(Value::as_str).unwrap_or("unknown Anthropic error");
        return Err(bad_response(format!("Anthropic error ({t}): {m}")));
    }
    let blocks = data
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| bad_response("response 'content' must be an array of blocks"))?;

    let mut text: Option<String> = None;
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut thinking: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("thinking" | "redacted_thinking") => thinking.push(block.clone()),
            Some("text") => {
                text.get_or_insert_with(String::new).push_str(block.get("text").and_then(Value::as_str).unwrap_or(""));
            }
            Some("tool_use") => {
                let id = block.get("id").and_then(Value::as_str).map(str::trim).unwrap_or("");
                if id.is_empty() {
                    return Err(bad_response("tool_use block with missing or empty id"));
                }
                if !seen.insert(id.to_string()) {
                    return Err(bad_response(format!("duplicate tool use id '{id}' in response")));
                }
                let input = match block.get("input") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({"raw": s})),
                    Some(v) => v.clone(),
                    None => Value::Object(Map::new()),
                };
                let name = block.get("name").and_then(Value::as_str).unwrap_or("unnamed_tool");
                let mut call = ToolCall::new(id, name, input);
                call.raw_arguments = Some(call.arguments.to_string());
                calls.push(call);
            }
            _ => {}
        }
    }

    let stop_reason = data.get("stop_reason").and_then(Value::as_str);
    let mut finish = map_stop_reason(stop_reason);
    let usage = data.get("usage").and_then(usage_from_value);

    if let Some(plan) = plan {
        match plan.mode {
            SchemaMode::Tool => {
                if let Some(pos) = calls.iter().position(|c| c.name == plan.tool_name) {
                    let call = calls.remove(pos);
                    let mut value = call.arguments;
                    if plan.wrapped {
                        if let Some(inner) = value.get(crate::request::WRAPPED_KEY).cloned() {
                            value = inner;
                        }
                    }
                    text = Some(value.to_string());
                    calls.clear();
                    if finish == "tool_calls" {
                        finish = "stop".into();
                    }
                }
            }
            SchemaMode::Native => {
                if plan.wrapped && calls.is_empty() {
                    text = text.map(|t| unwrap_output_text(&t));
                }
            }
        }
    }

    let mut message = Message::assistant_tool_calls(text, calls);
    if !thinking.is_empty() {
        message.provider_data = Some(json!({ THINKING_KEY: thinking }));
    }
    Ok(ModelResponse {
        message,
        usage,
        finish_reason: Some(finish),
        response_id: data.get("id").and_then(Value::as_str).map(String::from),
        response_model: data.get("model").and_then(Value::as_str).map(String::from),
    })
}

/// `{"value": X}` text from a wrapped native schema back to the JSON text of `X`.
pub(crate) fn unwrap_output_text(text: &str) -> String {
    if text.is_empty() {
        return text.to_string();
    }
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(m)) if m.len() == 1 && m.contains_key(crate::request::WRAPPED_KEY) => {
            m[crate::request::WRAPPED_KEY].to_string()
        }
        _ => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_reasons() {
        assert_eq!(map_stop_reason(Some("end_turn")), "stop");
        assert_eq!(map_stop_reason(Some("tool_use")), "tool_calls");
        assert_eq!(map_stop_reason(Some("max_tokens")), "length");
        assert_eq!(map_stop_reason(Some("model_context_window_exceeded")), "length");
        assert_eq!(map_stop_reason(Some("refusal")), "refusal");
        assert_eq!(map_stop_reason(Some("pause_turn")), "pause_turn");
        assert_eq!(map_stop_reason(Some("stop_sequence")), "stop");
        assert_eq!(map_stop_reason(None), "stop");
    }

    #[test]
    fn usage_includes_cache_tokens() {
        let u = usage_from_value(&json!({"input_tokens": 10, "output_tokens": 5, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 200})).unwrap();
        assert_eq!(u.prompt_tokens, Some(310));
        assert_eq!(u.completion_tokens, Some(5));
        assert_eq!(u.total_tokens, Some(315));
        assert_eq!(u.cache_creation_input_tokens, Some(100));
        assert_eq!(u.cache_read_input_tokens, Some(200));
        assert_eq!(u.cached_prompt_tokens, Some(200));
        assert!(usage_from_value(&json!({})).is_none());
    }

    #[test]
    fn error_object_is_rejected() {
        let r = parse_response(&json!({"type":"error","error":{"type":"api_error","message":"boom"}}), None);
        assert!(matches!(r, Err(NexuraError::ProviderResponse { .. })));
    }

    #[test]
    fn duplicate_or_empty_tool_ids_rejected() {
        let dup = json!({"content":[{"type":"tool_use","id":"a","name":"x","input":{}},{"type":"tool_use","id":"a","name":"y","input":{}}]});
        assert!(parse_response(&dup, None).is_err());
        let empty = json!({"content":[{"type":"tool_use","id":" ","name":"x","input":{}}]});
        assert!(parse_response(&empty, None).is_err());
    }
}
