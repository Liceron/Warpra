//! JSON Schema -> Gemini's OpenAPI-subset schema dialect.
//!
//! Gemini accepts only a subset of JSON Schema. `$ref`s are inlined, unsupported keywords
//! (`additionalProperties`, `$schema`, `title`, `default`, length/pattern constraints, ...) are
//! dropped, `type: [X, "null"]` becomes `type: X` + `nullable: true`, and `const` becomes a
//! one-value `enum`. Dropped constraints must still be enforced by the caller's own output
//! validation.
//!
//! Reference: <https://ai.google.dev/api/caching#Schema>

use serde_json::{Map, Value, json};

const GEMINI_KEYWORDS: &[&str] = &[
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "items",
    "properties",
    "required",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "propertyOrdering",
];

/// Copy of `schema` with local `$ref`s replaced by their definitions and `$defs` removed.
/// A reference that would recurse forever becomes a bare `{"type": "object"}`.
pub fn inline_refs(schema: &Value) -> Value {
    fn walk(root: &Value, node: &Value, stack: &mut Vec<String>) -> Value {
        let Value::Object(map) = node else { return node.clone() };
        if let Some(Value::String(r)) = map.get("$ref")
            && let Some(path) = r.strip_prefix("#/")
        {
            if stack.contains(r) {
                return json!({"type": "object"});
            }
            let mut target = Some(root);
            for part in path.split('/') {
                let part = part.replace("~1", "/").replace("~0", "~");
                target = target.and_then(|t| t.get(part.as_str()));
            }
            if let Some(t) = target {
                stack.push(r.clone());
                let merged = walk(root, t, stack);
                stack.pop();
                let siblings: Map<String, Value> =
                    map.iter().filter(|(k, _)| k.as_str() != "$ref").map(|(k, v)| (k.clone(), v.clone())).collect();
                let siblings = walk(root, &Value::Object(siblings), stack);
                let mut out = merged.as_object().cloned().unwrap_or_default();
                if let Value::Object(s) = siblings {
                    for (k, v) in s {
                        out.insert(k, v);
                    }
                }
                return Value::Object(out);
            }
        }
        let mut out = Map::new();
        for (k, v) in map {
            if k == "$defs" || k == "definitions" {
                continue;
            }
            let nv = match (k.as_str(), v) {
                ("properties" | "patternProperties", Value::Object(props)) => {
                    Value::Object(props.iter().map(|(n, s)| (n.clone(), walk(root, s, stack))).collect())
                }
                ("items" | "additionalProperties" | "not" | "if" | "then" | "else", _) => walk(root, v, stack),
                ("anyOf" | "oneOf" | "allOf" | "prefixItems", Value::Array(a)) => {
                    Value::Array(a.iter().map(|s| walk(root, s, stack)).collect())
                }
                _ => v.clone(),
            };
            out.insert(k.clone(), nv);
        }
        Value::Object(out)
    }
    match walk(schema, schema, &mut Vec::new()) {
        v @ Value::Object(_) => v,
        _ => json!({}),
    }
}

fn convert(node: &Value) -> Value {
    let Value::Object(map) = node else { return node.clone() };
    let mut out = Map::new();
    if let Some(c) = map.get("const")
        && !map.contains_key("enum")
    {
        out.insert("enum".into(), json!([c]));
    }
    for (key, value) in map {
        // `oneOf` is treated like `anyOf` (Gemini has no exclusive union).
        let key = if key == "oneOf" && !map.contains_key("anyOf") { "anyOf" } else { key.as_str() };
        if !GEMINI_KEYWORDS.contains(&key) {
            continue;
        }
        match (key, value) {
            ("properties", Value::Object(props)) => {
                out.insert(key.into(), Value::Object(props.iter().map(|(n, s)| (n.clone(), convert(s))).collect()));
            }
            ("items", _) => {
                out.insert(key.into(), convert(value));
            }
            ("anyOf", Value::Array(vs)) => {
                let variants: Vec<Value> = vs.iter().map(convert).collect();
                let null = json!({"type": "null"});
                let plain: Vec<Value> = variants.iter().filter(|v| **v != null).cloned().collect();
                if plain.len() == 1 && variants.len() == 2 {
                    if let Value::Object(p) = &plain[0] {
                        for (k, v) in p {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    out.insert("nullable".into(), Value::Bool(true));
                } else {
                    let chosen = if plain.is_empty() { variants.clone() } else { plain.clone() };
                    out.insert(key.into(), Value::Array(chosen));
                    if plain.len() != variants.len() {
                        out.insert("nullable".into(), Value::Bool(true));
                    }
                }
            }
            ("type", Value::Array(kinds)) => {
                let non_null: Vec<&Value> = kinds.iter().filter(|t| t.as_str() != Some("null")).collect();
                if non_null.len() != kinds.len() {
                    out.insert("nullable".into(), Value::Bool(true));
                }
                if non_null.len() == 1 {
                    out.insert("type".into(), non_null[0].clone());
                } else if !non_null.is_empty() {
                    out.insert("anyOf".into(), Value::Array(non_null.iter().map(|t| json!({"type": t})).collect()));
                }
            }
            ("enum", Value::Array(vs)) => {
                let non_null: Vec<Value> = vs.iter().filter(|v| !v.is_null()).cloned().collect();
                out.insert(key.into(), Value::Array(if non_null.is_empty() { vs.clone() } else { non_null.clone() }));
                if non_null.len() != vs.len() {
                    out.insert("nullable".into(), Value::Bool(true));
                }
            }
            _ => {
                out.insert(key.into(), value.clone());
            }
        }
    }
    Value::Object(out)
}

/// Convert a JSON Schema to Gemini's schema dialect (see module docs).
pub fn to_gemini_schema(schema: &Value) -> Value {
    match convert(&inline_refs(schema)) {
        v @ Value::Object(_) => v,
        _ => json!({}),
    }
}

/// True for an object schema without any declared property (Gemini rejects these as
/// function `parameters`; the declaration omits them instead).
pub fn is_empty_object_schema(schema: &Value) -> bool {
    let props_empty = schema.get("properties").and_then(Value::as_object).is_none_or(|p| p.is_empty());
    props_empty && schema.get("type").and_then(Value::as_str).is_none_or(|t| t == "object")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_unsupported_and_inlines_refs() {
        let s = json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": "Root",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "city": {"type": "string", "description": "City", "minLength": 1, "default": "x"},
                "unit": {"$ref": "#/$defs/Unit"},
                "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}, "maxItems": 3}
            },
            "required": ["city"],
            "$defs": {
                "Unit": {"type": "string", "enum": ["c", "f"], "title": "Unit"},
                "Tag": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0}}, "additionalProperties": false}
            }
        });
        let out = to_gemini_schema(&s);
        assert_eq!(
            out,
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                    "tags": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0}}}, "maxItems": 3}
                },
                "required": ["city"]
            })
        );
    }

    #[test]
    fn nullable_forms_and_const() {
        let s = json!({"type": "object", "properties": {
            "a": {"type": ["string", "null"]},
            "b": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "c": {"const": "fixed"},
            "d": {"enum": ["x", null]},
            "e": {"oneOf": [{"type": "string"}, {"type": "number"}]},
            "f": {"type": ["string", "number"]}
        }});
        let out = to_gemini_schema(&s);
        let p = &out["properties"];
        assert_eq!(p["a"], json!({"type": "string", "nullable": true}));
        assert_eq!(p["b"], json!({"type": "integer", "nullable": true}));
        assert_eq!(p["c"], json!({"enum": ["fixed"]}));
        assert_eq!(p["d"], json!({"enum": ["x"], "nullable": true}));
        assert_eq!(p["e"], json!({"anyOf": [{"type": "string"}, {"type": "number"}]}));
        assert_eq!(p["f"], json!({"anyOf": [{"type": "string"}, {"type": "number"}]}));
    }

    #[test]
    fn recursive_refs_terminate() {
        let s = json!({"$ref": "#/$defs/Node", "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}}});
        let out = to_gemini_schema(&s);
        assert_eq!(out["properties"]["next"], json!({"type": "object"}));
    }

    #[test]
    fn property_named_like_keyword_survives() {
        let s = json!({"type": "object", "properties": {"title": {"type": "string"}, "default": {"type": "string"}}});
        let out = to_gemini_schema(&s);
        assert!(out["properties"]["title"].is_object());
        assert!(out["properties"]["default"].is_object());
    }

    #[test]
    fn empty_object_detection() {
        assert!(is_empty_object_schema(&json!({"type": "object", "properties": {}})));
        assert!(is_empty_object_schema(&json!({"type": "object"})));
        assert!(!is_empty_object_schema(&json!({"type": "object", "properties": {"a": {"type": "string"}}})));
    }
}
