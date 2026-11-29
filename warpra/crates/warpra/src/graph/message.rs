//! `add_messages`: the message-list reducer (ids, replace-by-id, `RemoveMessage`, `REMOVE_ALL`).
//!
//! Messages use the `nexura_core::Message` JSON shape (`{"role", "content", "tool_calls", "id", ...}`).
//! Removal markers are `{"role": "remove", "id": "<id>"}` (see [`remove_message`]).

use std::collections::HashMap;

use serde_json::{json, Value};

use crate::channels::BinaryOperatorAggregate;
use crate::error::GraphError;

/// Id of the `RemoveMessage` that clears the whole list.
pub const REMOVE_ALL_MESSAGES: &str = "__remove_all__";

/// A `RemoveMessage` marker for `id`.
pub fn remove_message(id: impl Into<String>) -> Value {
    json!({"role": "remove", "id": id.into()})
}

fn is_remove(m: &Value) -> bool {
    matches!(m.get("role").and_then(Value::as_str), Some("remove"))
        || matches!(m.get("type").and_then(Value::as_str), Some("remove"))
}

fn role_for(t: &str) -> String {
    match t {
        "human" | "user" => "user",
        "ai" | "assistant" => "assistant",
        "system" => "system",
        "tool" | "function" => "tool",
        "remove" => "remove",
        other => other,
    }
    .to_string()
}

/// Coerce a message-like value (string, `[role, text]` pair, object) into a message object.
fn coerce(v: Value) -> Result<Value, GraphError> {
    match v {
        Value::String(s) => Ok(json!({"role": "user", "content": s})),
        Value::Array(a) if a.len() == 2 && a[0].is_string() && a[1].is_string() => {
            Ok(json!({"role": role_for(a[0].as_str().unwrap_or("user")), "content": a[1]}))
        }
        Value::Object(mut m) => {
            if !m.contains_key("role") {
                if let Some(t) = m.remove("type").or_else(|| m.remove("role")) {
                    m.insert("role".into(), Value::String(role_for(t.as_str().unwrap_or("user"))));
                } else {
                    return Err(GraphError::InvalidUpdate(format!("Message dict must contain 'role' and 'content' keys, got {}", Value::Object(m))));
                }
            }
            Ok(Value::Object(m))
        }
        other => Err(GraphError::InvalidUpdate(format!("Unsupported message type: {other}"))),
    }
}

fn to_messages(v: Value) -> Result<Vec<Value>, GraphError> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(a) if !(a.len() == 2 && a[0].is_string() && a[1].is_string()) => a.into_iter().map(coerce).collect(),
        other => Ok(vec![coerce(other)?]),
    }
}

fn has_id(m: &Value) -> bool {
    m.get("id").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn assign_id(m: &mut Value) {
    if !has_id(m) {
        if let Value::Object(o) = m {
            o.insert("id".into(), Value::String(uuid::Uuid::new_v4().to_string()));
        }
    }
}

/// Assign ids to messages lacking one (applied to writes before they are persisted, so replays
/// reuse the same ids). Accepts a single message or a list.
pub fn ensure_message_ids(v: &mut Value) {
    if crate::types::Overwrite::detect(v).is_some() {
        return; // overwrite markers are passed through untouched
    }
    let Ok(msgs) = to_messages(v.clone()) else { return };
    let mut msgs = msgs;
    for m in &mut msgs {
        if !is_remove(m) {
            assign_id(m);
        }
    }
    *v = Value::Array(msgs);
}

/// The `add_messages` reducer.
///
/// 1. both sides become lists of message objects;
/// 2. messages without an id get a uuid4;
/// 3. a `REMOVE_ALL` marker in `right` discards everything before it;
/// 4. messages whose id exists are replaced in place (or removed for `RemoveMessage`), others are
///    appended; removing an unknown id is an error.
pub fn add_messages(left: Value, right: Value) -> Result<Value, GraphError> {
    let mut left = to_messages(left)?;
    let mut right = to_messages(right)?;
    for m in left.iter_mut().chain(right.iter_mut()) {
        if !is_remove(m) {
            assign_id(m);
        }
    }
    if let Some(pos) = right.iter().rposition(|m| is_remove(m) && m.get("id").and_then(Value::as_str) == Some(REMOVE_ALL_MESSAGES)) {
        return Ok(Value::Array(right.split_off(pos + 1)));
    }
    let mut merged = left;
    let mut index: HashMap<String, usize> = merged.iter().enumerate().filter_map(|(i, m)| m.get("id").and_then(Value::as_str).map(|s| (s.to_string(), i))).collect();
    let mut to_remove: Vec<String> = Vec::new();
    for m in right {
        let id = m.get("id").and_then(Value::as_str).map(String::from);
        match id.as_ref().and_then(|i| index.get(i).copied().map(|p| (i.clone(), p))) {
            Some((id, pos)) => {
                if is_remove(&m) {
                    to_remove.push(id);
                } else {
                    to_remove.retain(|r| r != &id);
                    merged[pos] = m;
                }
            }
            None => {
                if is_remove(&m) {
                    return Err(GraphError::InvalidUpdate(format!(
                        "Attempting to delete a message with an ID that doesn't exist ('{}')",
                        id.unwrap_or_default()
                    )));
                }
                if let Some(i) = id {
                    index.insert(i, merged.len());
                }
                merged.push(m);
            }
        }
    }
    merged.retain(|m| !m.get("id").and_then(Value::as_str).is_some_and(|i| to_remove.iter().any(|r| r == i)));
    Ok(Value::Array(merged))
}

/// A channel for a `messages` key: starts as `[]`, folds with [`add_messages`] and assigns message
/// ids to writes before they are persisted.
pub fn message_channel() -> BinaryOperatorAggregate {
    BinaryOperatorAggregate::from_fn(add_messages).with_initial(Value::Array(Vec::new())).with_prepare(ensure_message_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(id: &str, text: &str) -> Value {
        json!({"role": "user", "content": text, "id": id})
    }

    fn ids(v: &Value) -> Vec<String> {
        v.as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_string()).collect()
    }

    #[test]
    fn appends_and_assigns_ids() {
        let r = add_messages(json!([msg("1", "a")]), json!([{"role": "assistant", "content": "b"}])).unwrap();
        let a = r.as_array().unwrap();
        assert_eq!(a.len(), 2);
        assert!(!a[1]["id"].as_str().unwrap().is_empty());
        let r = add_messages(json!([]), json!("hello")).unwrap();
        assert_eq!(r[0]["role"], "user");
        assert_eq!(r[0]["content"], "hello");
        assert!(r[0]["id"].is_string());
    }

    #[test]
    fn replace_by_id_keeps_position() {
        let r = add_messages(json!([msg("1", "a"), msg("2", "b")]), json!([msg("1", "A")])).unwrap();
        assert_eq!(ids(&r), ["1", "2"]);
        assert_eq!(r[0]["content"], "A");
    }

    #[test]
    fn remove_and_errors() {
        let r = add_messages(json!([msg("1", "a"), msg("2", "b")]), json!([remove_message("1")])).unwrap();
        assert_eq!(ids(&r), ["2"]);
        let e = add_messages(json!([msg("1", "a")]), json!([remove_message("zz")])).unwrap_err();
        assert_eq!(e.to_string(), "Attempting to delete a message with an ID that doesn't exist ('zz')");
        // duplicate removes are fine
        let r = add_messages(json!([msg("1", "a")]), json!([remove_message("1"), remove_message("1")])).unwrap();
        assert!(r.as_array().unwrap().is_empty());
    }

    #[test]
    fn remove_all_keeps_only_later_messages() {
        let r = add_messages(json!([msg("1", "a")]), json!([msg("2", "b"), remove_message(REMOVE_ALL_MESSAGES), msg("3", "c")])).unwrap();
        assert_eq!(ids(&r), ["3"]);
    }

    #[test]
    fn mixed_operations_and_duplicates_in_input() {
        let r = add_messages(json!([msg("1", "a"), msg("2", "b")]), json!([msg("3", "c"), msg("2", "B"), remove_message("1")])).unwrap();
        assert_eq!(ids(&r), ["2", "3"]);
        assert_eq!(r[0]["content"], "B");
        let r = add_messages(json!([]), json!([msg("1", "a"), msg("1", "b")])).unwrap();
        assert_eq!(r.as_array().unwrap().len(), 1);
        assert_eq!(r[0]["content"], "b");
    }

    #[test]
    fn non_list_and_tuple_inputs() {
        let r = add_messages(msg("1", "a"), msg("2", "b")).unwrap();
        assert_eq!(ids(&r), ["1", "2"]);
        let r = add_messages(json!([]), json!(["ai", "yo"])).unwrap();
        assert_eq!(r[0]["role"], "assistant");
        assert!(add_messages(json!([]), json!(7)).is_err());
    }

    #[test]
    fn ids_are_stable_once_prepared() {
        let mut w = json!([{"role": "user", "content": "x"}]);
        ensure_message_ids(&mut w);
        let id = w[0]["id"].clone();
        ensure_message_ids(&mut w);
        assert_eq!(w[0]["id"], id);
        let r1 = add_messages(json!([]), w.clone()).unwrap();
        let r2 = add_messages(r1.clone(), w).unwrap();
        assert_eq!(r2.as_array().unwrap().len(), 1, "replaying the same write must not duplicate");
    }

    #[test]
    fn result_is_a_new_list() {
        let left = json!([msg("1", "a")]);
        let r = add_messages(left.clone(), json!([])).unwrap();
        assert_eq!(left, r);
    }
}
