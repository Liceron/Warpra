//! A small JSON-Schema validator for tool arguments (the subset tool specs use).
//!
//! Supported keywords: `type` (string or list, `integer` aware), `enum`, `const`, `properties`,
//! `required`, `additionalProperties` (bool or schema), `items`, `minItems`, `maxItems`, `minimum`,
//! `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`, `pattern`,
//! `anyOf`, `oneOf`, `allOf`, `nullable`, and local `$ref` (`#/definitions/..`, `#/$defs/..`).
//! Unknown keywords are ignored (they never reject a value).

use serde_json::Value;

/// Validate `value` against `schema`; returns one human-readable message per violation
/// (empty when valid). Messages are prefixed with the JSON path, e.g. `/city: expected string`.
pub fn validate(schema: &Value, value: &Value) -> Vec<String> {
    let mut errs = Vec::new();
    check(schema, schema, value, "", 0, &mut errs);
    errs
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn type_ok(t: &str, v: &Value) -> bool {
    match t {
        "integer" => match v {
            Value::Number(n) => n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0),
            _ => false,
        },
        "number" => v.is_number(),
        other => type_name(v) == other,
    }
}

fn at(path: &str) -> &str {
    if path.is_empty() { "/" } else { path }
}

fn resolve<'a>(root: &'a Value, r: &str) -> Option<&'a Value> {
    root.pointer(r.strip_prefix('#')?)
}

fn check(root: &Value, schema: &Value, v: &Value, path: &str, depth: usize, errs: &mut Vec<String>) {
    if depth > 32 {
        return;
    }
    let Some(s) = schema.as_object() else { return };
    if let Some(r) = s.get("$ref").and_then(Value::as_str) {
        if let Some(t) = resolve(root, r) {
            check(root, t, v, path, depth + 1, errs);
        }
        return;
    }
    if s.get("nullable").and_then(Value::as_bool) == Some(true) && v.is_null() {
        return;
    }
    if let Some(t) = s.get("type") {
        let ok = match t {
            Value::String(t) => type_ok(t, v),
            Value::Array(ts) => ts.iter().filter_map(Value::as_str).any(|t| type_ok(t, v)),
            _ => true,
        };
        if !ok {
            let expected = match t {
                Value::String(t) => t.clone(),
                Value::Array(ts) => ts.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" or "),
                _ => String::new(),
            };
            errs.push(format!("{}: expected {expected}, got {}", at(path), type_name(v)));
            return;
        }
    }
    if let Some(e) = s.get("enum").and_then(Value::as_array) {
        if !e.contains(v) {
            errs.push(format!("{}: {v} is not one of {}", at(path), Value::Array(e.clone())));
        }
    }
    if let Some(c) = s.get("const") {
        if c != v {
            errs.push(format!("{}: expected constant {c}", at(path)));
        }
    }
    if let Some(all) = s.get("allOf").and_then(Value::as_array) {
        for sub in all {
            check(root, sub, v, path, depth + 1, errs);
        }
    }
    if let Some(any) = s.get("anyOf").and_then(Value::as_array) {
        if !any.iter().any(|sub| validate_sub(root, sub, v, path, depth)) {
            errs.push(format!("{}: does not match any of the allowed schemas", at(path)));
        }
    }
    if let Some(one) = s.get("oneOf").and_then(Value::as_array) {
        let n = one.iter().filter(|sub| validate_sub(root, sub, v, path, depth)).count();
        if n != 1 {
            errs.push(format!("{}: must match exactly one of the allowed schemas (matched {n})", at(path)));
        }
    }
    match v {
        Value::Object(m) => {
            if let Some(req) = s.get("required").and_then(Value::as_array) {
                for r in req.iter().filter_map(Value::as_str) {
                    if !m.contains_key(r) {
                        errs.push(format!("{}: missing required property '{r}'", at(path)));
                    }
                }
            }
            let props = s.get("properties").and_then(Value::as_object);
            for (k, val) in m {
                let child = format!("{path}/{k}");
                match props.and_then(|p| p.get(k)) {
                    Some(ps) => check(root, ps, val, &child, depth + 1, errs),
                    None => match s.get("additionalProperties") {
                        Some(Value::Bool(false)) => errs.push(format!("{}: unexpected property '{k}'", at(path))),
                        Some(sub @ Value::Object(_)) => check(root, sub, val, &child, depth + 1, errs),
                        _ => {}
                    },
                }
            }
        }
        Value::Array(a) => {
            if let Some(n) = s.get("minItems").and_then(Value::as_u64) {
                if (a.len() as u64) < n {
                    errs.push(format!("{}: expected at least {n} items", at(path)));
                }
            }
            if let Some(n) = s.get("maxItems").and_then(Value::as_u64) {
                if a.len() as u64 > n {
                    errs.push(format!("{}: expected at most {n} items", at(path)));
                }
            }
            if let Some(items) = s.get("items") {
                for (i, x) in a.iter().enumerate() {
                    check(root, items, x, &format!("{path}/{i}"), depth + 1, errs);
                }
            }
        }
        Value::String(st) => {
            let len = st.chars().count() as u64;
            if let Some(n) = s.get("minLength").and_then(Value::as_u64) {
                if len < n {
                    errs.push(format!("{}: string shorter than {n} characters", at(path)));
                }
            }
            if let Some(n) = s.get("maxLength").and_then(Value::as_u64) {
                if len > n {
                    errs.push(format!("{}: string longer than {n} characters", at(path)));
                }
            }
            if let Some(p) = s.get("pattern").and_then(Value::as_str) {
                if regex::Regex::new(p).is_ok_and(|re| !re.is_match(st)) {
                    errs.push(format!("{}: string does not match pattern '{p}'", at(path)));
                }
            }
        }
        Value::Number(n) => {
            let x = n.as_f64().unwrap_or(0.0);
            let lim = |k: &str| s.get(k).and_then(Value::as_f64);
            if let Some(m) = lim("minimum") {
                if x < m {
                    errs.push(format!("{}: {x} is less than the minimum of {m}", at(path)));
                }
            }
            if let Some(m) = lim("maximum") {
                if x > m {
                    errs.push(format!("{}: {x} is greater than the maximum of {m}", at(path)));
                }
            }
            if let Some(m) = lim("exclusiveMinimum") {
                if x <= m {
                    errs.push(format!("{}: {x} must be greater than {m}", at(path)));
                }
            }
            if let Some(m) = lim("exclusiveMaximum") {
                if x >= m {
                    errs.push(format!("{}: {x} must be less than {m}", at(path)));
                }
            }
        }
        _ => {}
    }
}

fn validate_sub(root: &Value, sub: &Value, v: &Value, path: &str, depth: usize) -> bool {
    let mut e = Vec::new();
    check(root, sub, v, path, depth + 1, &mut e);
    e.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 2},
                "days": {"type": "integer", "minimum": 1, "maximum": 5},
                "units": {"enum": ["c", "f"]},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                "geo": {"$ref": "#/definitions/geo"}
            },
            "required": ["city"],
            "additionalProperties": false,
            "definitions": {"geo": {"type": "object", "required": ["lat"], "properties": {"lat": {"type": "number"}}}}
        })
    }

    #[test]
    fn accepts_valid_values() {
        assert!(validate(&schema(), &json!({"city": "Paris", "days": 3, "units": "c", "tags": ["a"], "geo": {"lat": 1.5}})).is_empty());
        assert!(validate(&json!({"type": "object"}), &json!({"anything": 1})).is_empty());
        assert!(validate(&json!({"type": "integer"}), &json!(2.0)).is_empty());
    }

    #[test]
    fn reports_each_violation_with_a_path() {
        let e = validate(&schema(), &json!({"days": 9, "units": "k", "tags": ["a", 2, "c"], "extra": 1, "geo": {}}));
        let joined = e.join(" | ");
        assert!(joined.contains("missing required property 'city'"), "{joined}");
        assert!(joined.contains("/days: 9 is greater than the maximum of 5"), "{joined}");
        assert!(joined.contains("/units"), "{joined}");
        assert!(joined.contains("/tags/1: expected string, got integer"), "{joined}");
        assert!(joined.contains("/tags: expected at most 2 items"), "{joined}");
        assert!(joined.contains("unexpected property 'extra'"), "{joined}");
        assert!(joined.contains("/geo: missing required property 'lat'"), "{joined}");
    }

    #[test]
    fn type_mismatch_unions_and_combinators() {
        assert_eq!(validate(&json!({"type": "string"}), &json!(1)).len(), 1);
        assert!(validate(&json!({"type": ["string", "null"]}), &json!(null)).is_empty());
        assert!(validate(&json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}), &json!(3)).is_empty());
        assert_eq!(validate(&json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}), &json!(true)).len(), 1);
        assert_eq!(validate(&json!({"oneOf": [{"type": "number"}, {"type": "integer"}]}), &json!(3)).len(), 1);
        assert!(validate(&json!({"type": "string", "pattern": "^a+$"}), &json!("aaa")).is_empty());
        assert_eq!(validate(&json!({"type": "string", "pattern": "^a+$"}), &json!("b")).len(), 1);
        assert!(validate(&json!({"type": "string", "nullable": true}), &json!(null)).is_empty());
    }
}
