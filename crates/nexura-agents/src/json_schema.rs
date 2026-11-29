//! Small JSON-schema toolkit for structured output and tool arguments (no external validator).
//!
//! * [`check_schema`] rejects schemas outside the supported keyword subset.
//! * [`validate_instance`] returns readable error lines (at most 8) that the runner sends back
//!   to the model on an output retry. Message formats follow the Python SDK's `json_schema.py`.

use std::collections::BTreeSet;

use nexura_core::{NexuraError, Result};
use serde_json::{Map, Value};

use nexura_core::canonical::python_float_repr as canonical_float;

/// Keywords a schema used as `output_type` may contain.
pub const SUPPORTED_KEYWORDS: &[&str] = &[
    "$comment",
    "$defs",
    "$ref",
    "$schema",
    "additionalProperties",
    "const",
    "description",
    "enum",
    "items",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "properties",
    "required",
    "title",
    "type",
];

const TYPES: &[&str] = &["string", "number", "integer", "boolean", "object", "array", "null"];
const MAX_ERRORS: usize = 8;

fn is_number(v: &Value) -> bool {
    v.is_number()
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn resolve<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let name = reference.strip_prefix("#/$defs/")?;
    let node = root.get("$defs")?.as_object()?.get(name)?;
    node.is_object().then_some(node)
}

/// Python-style `repr()` of a JSON value (used in messages so they match the Python SDK).
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number_text(n),
        Value::String(s) => {
            if s.contains('\'') && !s.contains('"') {
                format!("\"{}\"", s.replace('\\', "\\\\"))
            } else {
                format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'").replace('\n', "\\n"))
            }
        }
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn number_text(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        canonical_float(n.as_f64().unwrap_or(0.0))
    }
}

/// Raise a validation error naming unsupported keywords or malformed parts of `schema`.
pub fn check_schema(schema: &Value) -> Result<()> {
    if !schema.is_object() {
        return Err(NexuraError::Validation("output_type schema must be a JSON-schema dict.".into()));
    }
    let mut problems = Vec::new();
    check_node(schema, schema, "$", &mut problems);
    if problems.is_empty() {
        return Ok(());
    }
    let shown = problems.iter().take(MAX_ERRORS).cloned().collect::<Vec<_>>().join("; ");
    Err(NexuraError::Validation(format!(
        "Invalid output_type JSON schema: {shown}. Supported keywords: {}.",
        SUPPORTED_KEYWORDS.join(", ")
    )))
}

fn check_node(root: &Value, node: &Value, path: &str, problems: &mut Vec<String>) {
    let Some(obj) = node.as_object() else {
        problems.push(format!("{path} must be an object"));
        return;
    };
    let unknown: Vec<String> = obj
        .keys()
        .filter(|k| !SUPPORTED_KEYWORDS.contains(&k.as_str()))
        .map(|k| format!("'{k}'"))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !unknown.is_empty() {
        problems.push(format!("unsupported keyword(s) {} at {path}", unknown.join(", ")));
    }
    if let Some(declared) = obj.get("type") {
        let names: Vec<&Value> = match declared {
            Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        let strs: Vec<&str> = names.iter().filter_map(|v| v.as_str()).collect();
        let uniq: BTreeSet<&&str> = strs.iter().collect();
        if names.is_empty() || strs.len() != names.len() || !strs.iter().all(|s| TYPES.contains(s)) || uniq.len() != strs.len() {
            problems.push(format!("'type' at {path} must be one of {TYPES:?} or a list of them"));
        }
    }
    if let Some(req) = obj.get("required") {
        if !req.as_array().is_some_and(|a| a.iter().all(|r| r.is_string())) {
            problems.push(format!("'required' at {path} must be a list of strings"));
        }
    }
    if let Some(e) = obj.get("enum") {
        if e.as_array().is_none_or(|a| a.is_empty()) {
            problems.push(format!("'enum' at {path} must be a non-empty list"));
        }
    }
    for key in ["minimum", "maximum"] {
        if obj.get(key).is_some_and(|v| !is_number(v)) {
            problems.push(format!("'{key}' at {path} must be a number"));
        }
    }
    for key in ["minLength", "maxLength", "minItems", "maxItems"] {
        if let Some(v) = obj.get(key) {
            if v.as_u64().is_none() {
                problems.push(format!("'{key}' at {path} must be an integer >= 0"));
            }
        }
    }
    for key in ["description", "title"] {
        if obj.get(key).is_some_and(|v| !v.is_string()) {
            problems.push(format!("'{key}' at {path} must be a string"));
        }
    }
    if let Some(r) = obj.get("$ref") {
        let ok = r.as_str().is_some_and(|s| resolve(root, s).is_some());
        if !ok {
            problems.push(format!(
                "'$ref' at {path} must point to a local '#/$defs/<name>' that exists, got {}",
                py_repr(r)
            ));
        }
    }
    if let Some(props) = obj.get("properties") {
        match props.as_object() {
            None => problems.push(format!("'properties' at {path} must be an object")),
            Some(m) => {
                for (name, sub) in m {
                    check_node(root, sub, &format!("{path}.{name}"), problems);
                }
            }
        }
    }
    if let Some(items) = obj.get("items") {
        check_node(root, items, &format!("{path}[]"), problems);
    }
    if let Some(extra) = obj.get("additionalProperties") {
        if !extra.is_boolean() {
            check_node(root, extra, &format!("{path}.*"), problems);
        }
    }
    if let Some(defs) = obj.get("$defs") {
        match defs.as_object() {
            None => problems.push(format!("'$defs' at {path} must be an object")),
            Some(m) => {
                for (name, sub) in m {
                    check_node(root, sub, &format!("$defs.{name}"), problems);
                }
            }
        }
    }
}

/// Validate `value` against `schema`; returns human readable errors (empty when valid).
///
/// `show_values = false` leaves checked values out of the messages (only locations, expected
/// types and limits) for text that has not passed output guardrails yet.
pub fn validate_instance(schema: &Value, value: &Value, show_values: bool) -> Vec<String> {
    let mut errors = Vec::new();
    validate(schema, schema, value, "$", &mut errors, 0, show_values);
    errors
}

fn matches_type(name: &str, v: &Value) -> bool {
    match name {
        "number" => v.as_f64().is_some_and(f64::is_finite) && v.is_number(),
        "integer" => match v {
            Value::Number(n) => n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0),
            _ => false,
        },
        other => matches!(
            (other, v),
            ("string", Value::String(_)) | ("boolean", Value::Bool(_)) | ("null", Value::Null) | ("object", Value::Object(_)) | ("array", Value::Array(_))
        ),
    }
}

/// JSON equality where `true` never equals `1`.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Bool(_), _) | (_, Value::Bool(_)) => false,
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

fn validate(root: &Value, node: &Value, value: &Value, path: &str, errors: &mut Vec<String>, depth: usize, show: bool) {
    if errors.len() >= MAX_ERRORS {
        return;
    }
    if depth > 64 {
        errors.push(format!("{path}: schema recursion too deep"));
        return;
    }
    let Some(obj) = node.as_object() else { return };
    let mut owned: Map<String, Value>;
    let mut obj = obj;
    if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(target) = resolve(root, r) {
            validate(root, target, value, path, errors, depth + 1, show);
        }
        owned = obj.clone();
        owned.remove("$ref");
        if owned.is_empty() {
            return;
        }
        obj = &owned;
    }
    if let Some(declared) = obj.get("type") {
        let names: Vec<&str> = match declared {
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            Value::String(s) => vec![s.as_str()],
            _ => vec![],
        };
        if !names.is_empty() && !names.iter().any(|n| matches_type(n, value)) {
            errors.push(format!("{path}: expected {}, got {}", names.join(" or "), type_name(value)));
            return;
        }
    }
    if let Some(Value::Array(options)) = obj.get("enum") {
        if !options.iter().any(|o| same(value, o)) {
            let shown = if show { py_repr(value) } else { "the value".into() };
            errors.push(format!("{path}: {shown} is not one of {}", py_repr(&Value::Array(options.clone()))));
        }
    }
    if let Some(c) = obj.get("const") {
        if !same(value, c) {
            let got = if show { format!(", got {}", py_repr(value)) } else { String::new() };
            errors.push(format!("{path}: expected the constant {}{got}", py_repr(c)));
        }
    }
    if let Value::Number(n) = value {
        let f = n.as_f64().unwrap_or(0.0);
        let number = if show { number_text(n) } else { "the value".into() };
        if let Some(m) = obj.get("minimum").and_then(Value::as_f64) {
            if f < m {
                errors.push(format!("{path}: {number} is less than the minimum {}", num_text(&obj["minimum"])));
            }
        }
        if let Some(m) = obj.get("maximum").and_then(Value::as_f64) {
            if f > m {
                errors.push(format!("{path}: {number} is greater than the maximum {}", num_text(&obj["maximum"])));
            }
        }
    }
    if let Value::String(s) = value {
        let len = s.chars().count() as u64;
        if let Some(m) = obj.get("minLength").and_then(Value::as_u64) {
            if len < m {
                errors.push(format!("{path}: text is shorter than minLength {m}"));
            }
        }
        if let Some(m) = obj.get("maxLength").and_then(Value::as_u64) {
            if len > m {
                errors.push(format!("{path}: text is longer than maxLength {m}"));
            }
        }
    }
    if let Value::Array(items) = value {
        if let Some(m) = obj.get("minItems").and_then(Value::as_u64) {
            if (items.len() as u64) < m {
                errors.push(format!("{path}: has {} items, minItems is {m}", items.len()));
            }
        }
        if let Some(m) = obj.get("maxItems").and_then(Value::as_u64) {
            if items.len() as u64 > m {
                errors.push(format!("{path}: has {} items, maxItems is {m}", items.len()));
            }
        }
        if let Some(item_schema) = obj.get("items").filter(|v| v.is_object()) {
            for (i, el) in items.iter().enumerate() {
                validate(root, item_schema, el, &format!("{path}[{i}]"), errors, depth + 1, show);
            }
        }
    }
    if let Value::Object(members) = value {
        if let Some(Value::Array(req)) = obj.get("required") {
            for name in req.iter().filter_map(Value::as_str) {
                if !members.contains_key(name) {
                    errors.push(format!("{path}: missing required property '{name}'"));
                }
            }
        }
        let empty = Map::new();
        let props = obj.get("properties").and_then(Value::as_object).unwrap_or(&empty);
        let extra = obj.get("additionalProperties");
        for (name, member) in members {
            if let Some(sub) = props.get(name) {
                validate(root, sub, member, &format!("{path}.{name}"), errors, depth + 1, show);
            } else if matches!(extra, Some(Value::Bool(false))) {
                if show {
                    errors.push(format!("{path}: unexpected property '{name}'"));
                } else {
                    errors.push(format!("{path}: unexpected property"));
                }
            } else if let Some(sub) = extra.filter(|e| e.is_object()) {
                let where_ = if show { format!("{path}.{name}") } else { format!("{path}.*") };
                validate(root, sub, member, &where_, errors, depth + 1, show);
            }
        }
    }
    errors.truncate(MAX_ERRORS);
}

fn num_text(v: &Value) -> String {
    v.as_number().map(number_text).unwrap_or_default()
}

/// Serialize like Python's `json.dumps(value, ensure_ascii=False)` (`", "` and `": "` separators).
pub fn json_dumps_py(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(json_dumps_py).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap_or_default(), json_dumps_py(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> Value {
        json!({"type":"object","required":["name","age"],"additionalProperties":false,
            "properties":{"name":{"type":"string","minLength":2},"age":{"type":"integer","minimum":0,"maximum":150},
            "tags":{"type":"array","items":{"type":"string"},"maxItems":2},"kind":{"enum":["a","b"]}}})
    }

    #[test]
    fn valid_passes() {
        assert!(validate_instance(&schema(), &json!({"name":"Bo","age":3.0,"tags":["x"]}), true).is_empty());
    }

    #[test]
    fn error_formats() {
        let e = validate_instance(&schema(), &json!({"name":"B","age":-1,"tags":["a","b","c"],"kind":"z","x":1}), true);
        assert!(e.contains(&"$.name: text is shorter than minLength 2".to_string()), "{e:?}");
        assert!(e.contains(&"$.age: -1 is less than the minimum 0".to_string()));
        assert!(e.contains(&"$.tags: has 3 items, maxItems is 2".to_string()));
        assert!(e.contains(&"$.kind: 'z' is not one of ['a', 'b']".to_string()));
        assert!(e.contains(&"$: unexpected property 'x'".to_string()));
        let e = validate_instance(&schema(), &json!({"age":"x"}), true);
        assert!(e.contains(&"$: missing required property 'name'".to_string()));
        assert!(e.contains(&"$.age: expected integer, got string".to_string()));
    }

    #[test]
    fn hidden_values() {
        let e = validate_instance(&schema(), &json!({"name":"Bo","age":-5,"secret":1}), false);
        assert!(e.contains(&"$.age: the value is less than the minimum 0".to_string()), "{e:?}");
        assert!(e.contains(&"$: unexpected property".to_string()));
    }

    #[test]
    fn bool_is_not_number_and_enum_strict() {
        let e = validate_instance(&json!({"type":"number"}), &json!(true), true);
        assert_eq!(e, vec!["$: expected number, got boolean"]);
        let e = validate_instance(&json!({"enum":[1]}), &json!(true), true);
        assert_eq!(e, vec!["$: True is not one of [1]"]);
    }

    #[test]
    fn refs_and_caps() {
        let s = json!({"$defs":{"p":{"type":"string"}},"type":"array","items":{"$ref":"#/$defs/p"}});
        assert_eq!(validate_instance(&s, &json!(["a", 1]), true), vec!["$[1]: expected string, got integer"]);
        let many = json!({"type":"array","items":{"type":"string"}});
        let e = validate_instance(&many, &json!([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), true);
        assert_eq!(e.len(), 8);
    }

    #[test]
    fn check_schema_rejects() {
        let e = check_schema(&json!({"type":"object","oneOf":[]})).unwrap_err().to_string();
        assert!(e.contains("unsupported keyword(s) 'oneOf' at $"), "{e}");
        assert!(check_schema(&json!({"type":"nope"})).is_err());
        assert!(check_schema(&json!({"$ref":"#/$defs/x"})).is_err());
        assert!(check_schema(&json!({"type":"object","properties":{"a":{"type":"string","enum":[]}}})).is_err());
        assert!(check_schema(&schema()).is_ok());
        assert!(check_schema(&json!("x")).is_err());
    }
}
