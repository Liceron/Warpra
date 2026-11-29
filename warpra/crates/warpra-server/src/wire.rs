//! Message wire shape conversion (spec 3.12).
//!
//! State is stored with `nexura_core::Message` JSON (`role`, `content`, `tool_calls[{id,name,arguments}]`, ...).
//! Python clients expect LangChain message dicts (`type`, `content`, `tool_calls[{id,name,args,type}]`, ...).
//! For graphs whose [`WireMessages`] is `LangChain` (the default), every message under one of the graph's
//! message keys is rewritten on the way out ([`values_to_wire`]) and on the way in ([`values_from_wire`]).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::ApiError;

/// Message shape a graph exposes on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireMessages {
    /// LangChain message dicts (default).
    #[default]
    #[serde(rename = "langchain")]
    LangChain,
    /// `nexura_core::Message` JSON, untouched.
    Native,
}

const NATIVE_ROLES: [&str; 5] = ["user", "assistant", "system", "tool", "remove"];

fn is_native(m: &Map<String, Value>) -> bool {
    !m.contains_key("type") && m.get("role").and_then(Value::as_str).is_some_and(|r| NATIVE_ROLES.contains(&r))
}

fn is_langchain(m: &Map<String, Value>) -> bool {
    m.contains_key("type") && !m.contains_key("role")
}

/// Convert one native message to the LangChain wire shape. Anything that is not a native message
/// (already LangChain-shaped, strings, ...) is returned unchanged.
pub fn message_to_wire(m: &Value) -> Value {
    let Some(o) = m.as_object() else { return m.clone() };
    if !is_native(o) {
        return m.clone();
    }
    let role = o.get("role").and_then(Value::as_str).unwrap_or("user");
    let chunk = o.get("chunk").and_then(Value::as_bool).unwrap_or(false);
    let ty = match role {
        "user" => "human",
        "assistant" if chunk => "AIMessageChunk",
        "assistant" => "ai",
        other => other,
    };
    let mut out = Map::new();
    let content = match o.get("content") {
        None | Some(Value::Null) => Value::String(String::new()),
        Some(c) => c.clone(),
    };
    out.insert("content".into(), content);
    out.insert("additional_kwargs".into(), Value::Object(Map::new()));
    out.insert("response_metadata".into(), o.get("provider_data").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| Value::Object(Map::new())));
    out.insert("type".into(), Value::String(ty.into()));
    out.insert("name".into(), o.get("name").cloned().unwrap_or(Value::Null));
    out.insert("id".into(), o.get("id").cloned().unwrap_or(Value::Null));
    if role == "assistant" {
        let calls: Vec<Value> = o
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|c| {
                        let mut t = Map::new();
                        t.insert("name".into(), c.get("name").cloned().unwrap_or(Value::Null));
                        t.insert("args".into(), c.get("arguments").cloned().unwrap_or_else(|| Value::Object(Map::new())));
                        t.insert("id".into(), c.get("id").cloned().unwrap_or(Value::Null));
                        t.insert("type".into(), Value::String("tool_call".into()));
                        Value::Object(t)
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.insert("tool_calls".into(), Value::Array(calls));
        out.insert("invalid_tool_calls".into(), Value::Array(Vec::new()));
        out.insert("usage_metadata".into(), o.get("usage_metadata").cloned().unwrap_or(Value::Null));
    }
    if role == "tool" {
        out.insert("tool_call_id".into(), o.get("tool_call_id").cloned().unwrap_or(Value::Null));
        let err = o.get("is_error").and_then(Value::as_bool).unwrap_or(false);
        out.insert("status".into(), Value::String(if err { "error" } else { "success" }.into()));
    }
    const MAPPED: [&str; 10] = ["role", "content", "tool_calls", "tool_call_id", "name", "id", "is_error", "provider_data", "chunk", "usage_metadata"];
    for (k, v) in o {
        if !MAPPED.contains(&k.as_str()) && !out.contains_key(k) {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

fn content_from_wire(c: &Value, param: &str) -> Result<Value, ApiError> {
    match c {
        Value::Array(blocks) => {
            let mut text = String::new();
            for b in blocks {
                match b {
                    Value::String(s) => text.push_str(s),
                    Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                        text.push_str(o.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    _ => {
                        return Err(ApiError::unprocessable("unsupported_content_block", "only text content blocks are supported in message content").with_param(param));
                    }
                }
            }
            Ok(Value::String(text))
        }
        other => Ok(other.clone()),
    }
}

/// Convert one LangChain-shaped message to the native shape. Native (`role`) messages and other values
/// pass through unchanged.
pub fn message_from_wire(m: &Value, param: &str) -> Result<Value, ApiError> {
    let Some(o) = m.as_object() else { return Ok(m.clone()) };
    if !is_langchain(o) {
        return Ok(m.clone());
    }
    let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
    let role = match ty {
        "human" | "user" | "HumanMessageChunk" => "user",
        "ai" | "assistant" | "AIMessageChunk" => "assistant",
        "system" | "SystemMessageChunk" => "system",
        "tool" | "ToolMessageChunk" | "function" => "tool",
        "remove" => "remove",
        // not a message type we know: leave it to the engine's own coercion
        _ => return Ok(m.clone()),
    };
    let mut out = Map::new();
    out.insert("role".into(), Value::String(role.into()));
    for (k, v) in o {
        match k.as_str() {
            "type" | "additional_kwargs" | "invalid_tool_calls" | "usage_metadata" | "example" => {}
            "content" => {
                out.insert("content".into(), content_from_wire(v, param)?);
            }
            "tool_calls" => {
                let calls: Vec<Value> = v
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|c| {
                                let mut t = Map::new();
                                t.insert("id".into(), c.get("id").cloned().unwrap_or(Value::Null));
                                t.insert("name".into(), c.get("name").cloned().unwrap_or(Value::Null));
                                t.insert("arguments".into(), c.get("args").or_else(|| c.get("arguments")).cloned().unwrap_or_else(|| Value::Object(Map::new())));
                                Value::Object(t)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !calls.is_empty() {
                    out.insert("tool_calls".into(), Value::Array(calls));
                }
            }
            "status" => {
                if v.as_str() == Some("error") {
                    out.insert("is_error".into(), Value::Bool(true));
                }
            }
            "response_metadata" => {
                if v.as_object().is_some_and(|o| !o.is_empty()) {
                    out.insert("provider_data".into(), v.clone());
                }
            }
            "name" | "id" | "tool_call_id" if v.is_null() => {}
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(Value::Object(out))
}

/// Rewrite the messages under `message_keys` of a state value for output. Non-object roots and
/// [`WireMessages::Native`] graphs are returned unchanged.
pub fn values_to_wire(values: &Value, message_keys: &[String], mode: WireMessages) -> Value {
    if mode == WireMessages::Native {
        return values.clone();
    }
    let Some(o) = values.as_object() else { return values.clone() };
    let mut out = o.clone();
    for k in message_keys {
        if let Some(v) = out.get_mut(k) {
            let new = match &*v {
                Value::Array(a) => Value::Array(a.iter().map(message_to_wire).collect()),
                Value::Object(_) => message_to_wire(v),
                other => other.clone(),
            };
            *v = new;
        }
    }
    Value::Object(out)
}

/// Rewrite LangChain-shaped messages under `message_keys` of an input / update value to the native
/// shape. `param` names the request field for 422 errors.
pub fn values_from_wire(values: &Value, message_keys: &[String], mode: WireMessages, param: &str) -> Result<Value, ApiError> {
    if mode == WireMessages::Native {
        return Ok(values.clone());
    }
    let Some(o) = values.as_object() else { return Ok(values.clone()) };
    let mut out = o.clone();
    for k in message_keys {
        if let Some(v) = out.get_mut(k) {
            let p = format!("{param}.{k}");
            let new = match &*v {
                Value::Array(a) => Value::Array(a.iter().map(|m| message_from_wire(m, &p)).collect::<Result<_, _>>()?),
                Value::Object(_) => message_from_wire(v, &p)?,
                other => other.clone(),
            };
            *v = new;
        }
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn keys() -> Vec<String> {
        vec!["messages".to_string()]
    }

    #[test]
    fn native_to_langchain() {
        let v = json!({"messages": [
            {"role": "user", "content": "hi", "id": "1"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1}}], "provider_data": {"model": "m"}},
            {"role": "tool", "content": "boom", "tool_call_id": "c1", "is_error": true, "id": "3"},
            {"role": "assistant", "content": "par", "id": "4", "chunk": true}
        ], "other": 1});
        let w = values_to_wire(&v, &keys(), WireMessages::LangChain);
        let m = &w["messages"];
        assert_eq!(m[0]["type"], "human");
        assert!(m[0].get("role").is_none());
        assert_eq!(m[0]["additional_kwargs"], json!({}));
        assert_eq!(m[1]["type"], "ai");
        assert_eq!(m[1]["content"], "");
        assert_eq!(m[1]["id"], Value::Null);
        assert_eq!(m[1]["tool_calls"], json!([{"name": "add", "args": {"a": 1}, "id": "c1", "type": "tool_call"}]));
        assert_eq!(m[1]["invalid_tool_calls"], json!([]));
        assert_eq!(m[1]["usage_metadata"], Value::Null);
        assert_eq!(m[1]["response_metadata"], json!({"model": "m"}));
        assert_eq!(m[2]["type"], "tool");
        assert_eq!(m[2]["status"], "error");
        assert_eq!(m[3]["type"], "AIMessageChunk");
        assert!(m[3].get("chunk").is_none());
        assert_eq!(w["other"], 1);
        // native graphs are untouched; LangChain input passes through
        assert_eq!(values_to_wire(&v, &keys(), WireMessages::Native), v);
        let lc = json!({"messages": [{"type": "human", "content": "x"}]});
        assert_eq!(values_to_wire(&lc, &keys(), WireMessages::LangChain), lc);
    }

    #[test]
    fn langchain_to_native_round_trip() {
        let v = json!({"messages": [
            {"role": "user", "content": "hi", "id": "1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1}}], "id": "2"},
            {"role": "tool", "content": "boom", "tool_call_id": "c1", "is_error": true, "id": "3", "name": "add"}
        ]});
        let w = values_to_wire(&v, &keys(), WireMessages::LangChain);
        let back = values_from_wire(&w, &keys(), WireMessages::LangChain, "values").unwrap();
        assert_eq!(back, v);
    }

    #[test]
    fn input_rules() {
        let v = json!({"messages": [
            {"type": "human", "content": [{"type": "text", "text": "a"}, "b"]},
            {"type": "AIMessageChunk", "content": "x", "response_metadata": {}},
            {"role": "user", "content": "openai style"},
            {"type": "remove", "id": "9"}
        ]});
        let n = values_from_wire(&v, &keys(), WireMessages::LangChain, "input").unwrap();
        assert_eq!(n["messages"][0], json!({"role": "user", "content": "ab"}));
        assert_eq!(n["messages"][1], json!({"role": "assistant", "content": "x"}));
        assert_eq!(n["messages"][2], json!({"role": "user", "content": "openai style"}));
        assert_eq!(n["messages"][3], json!({"role": "remove", "id": "9"}));
        let bad = json!({"messages": [{"type": "human", "content": [{"type": "image_url", "image_url": "x"}]}]});
        let e = values_from_wire(&bad, &keys(), WireMessages::LangChain, "input").unwrap_err();
        assert_eq!(e.code, "unsupported_content_block");
        assert_eq!(e.param.as_deref(), Some("input.messages"));
    }
}
