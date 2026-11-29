//! 2026-07-28 request-metadata headers: `Mcp-Method`, `Mcp-Name`, `Mcp-Param-<Name>`.
//!
//! Body fields are mirrored into headers so gateways can route without parsing JSON; a server that
//! reads the body checks they agree. Spec:
//! <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>.

use std::collections::BTreeMap;

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::Value;

/// `MCP-Protocol-Version`.
pub const PROTOCOL_VERSION_HEADER: &str = "MCP-Protocol-Version";
/// `Mcp-Method`.
pub const METHOD_HEADER: &str = "Mcp-Method";
/// `Mcp-Name`.
pub const NAME_HEADER: &str = "Mcp-Name";
/// `Mcp-Param-` prefix.
pub const PARAM_HEADER_PREFIX: &str = "Mcp-Param-";
/// Schema annotation naming the header of a tool parameter.
pub const X_MCP_HEADER: &str = "x-mcp-header";
/// `Mcp-Session-Id` (handshake revisions).
pub const SESSION_HEADER: &str = "Mcp-Session-Id";

const MAX_SAFE_INTEGER: i64 = (1 << 53) - 1;

/// Param name to header token map, keyed by the property path in the arguments.
pub type HeaderPaths = BTreeMap<Vec<String>, String>;

/// The method parameter mirrored into `Mcp-Name`.
pub fn name_key(method: &str) -> Option<&'static str> {
    match method {
        "tools/call" | "prompts/get" => Some("name"),
        "resources/read" => Some("uri"),
        _ => None,
    }
}

fn is_sentinel(v: &str) -> bool {
    v.len() >= 11 && v.starts_with("=?base64?") && v.ends_with("?=")
}

fn visible_ascii(v: &str) -> bool {
    v.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Encode a header value: verbatim when plain visible ASCII, else `=?base64?<b64>?=`.
pub fn encode_value(v: &str) -> String {
    if visible_ascii(v) && v == v.trim() && !is_sentinel(v) {
        v.to_string()
    } else {
        format!("=?base64?{}?=", STANDARD.encode(v.as_bytes()))
    }
}

/// Inverse of [`encode_value`]; `None` for a malformed sentinel.
pub fn decode_value(v: &str) -> Option<String> {
    if !is_sentinel(v) {
        return Some(v.to_string());
    }
    let payload = &v["=?base64?".len()..v.len() - 2];
    let raw = STANDARD.decode(payload).ok()?;
    if STANDARD.encode(&raw) != payload {
        return None;
    }
    String::from_utf8(raw).ok()
}

/// True when the value is visible ASCII (or empty).
pub fn header_safe(v: &str) -> bool {
    visible_ascii(v)
}

fn is_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

const ONE_SCHEMA: [&str; 11] = [
    "items",
    "contains",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
];
const SCHEMA_LIST: [&str; 4] = ["allOf", "anyOf", "oneOf", "prefixItems"];
const SCHEMA_MAP: [&str; 4] = ["patternProperties", "dependentSchemas", "$defs", "definitions"];

fn walk(node: &Value, path: Option<Vec<String>>, out: &mut Vec<(Option<Vec<String>>, Value)>) {
    let Some(obj) = node.as_object() else { return };
    out.push((path.clone(), node.clone()));
    for (key, value) in obj {
        if key == "properties" {
            if let Some(props) = value.as_object() {
                for (name, sub) in props {
                    let p = path.as_ref().map(|p| {
                        let mut p = p.clone();
                        p.push(name.clone());
                        p
                    });
                    walk(sub, p, out);
                }
            }
        } else if ONE_SCHEMA.contains(&key.as_str()) {
            walk(value, None, out);
        } else if SCHEMA_LIST.contains(&key.as_str()) {
            for sub in value.as_array().into_iter().flatten() {
                walk(sub, None, out);
            }
        } else if SCHEMA_MAP.contains(&key.as_str()) {
            for sub in value.as_object().into_iter().flat_map(|m| m.values()) {
                walk(sub, None, out);
            }
        }
    }
}

/// Property paths annotated with `x-mcp-header`.
///
/// Errors (the tool definition is invalid) when an annotation is empty, not an RFC 9110 token,
/// duplicated case-insensitively, on a non-primitive or `number` property, or not reachable from
/// the root through `properties` keys alone.
pub fn header_paths(input_schema: &Value) -> Result<HeaderPaths, String> {
    let mut nodes = Vec::new();
    walk(input_schema, Some(Vec::new()), &mut nodes);
    let mut found = HeaderPaths::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for (path, node) in nodes {
        let Some(tok) = node.get(X_MCP_HEADER) else { continue };
        let path = match path {
            Some(p) if !p.is_empty() => p,
            _ => return Err("x-mcp-header must sit on a property reached only through 'properties'.".into()),
        };
        let where_ = path.join(".");
        let token = match tok.as_str() {
            Some(t) if is_token(t) => t,
            _ => return Err(format!("x-mcp-header on '{where_}' must be a non-empty RFC 9110 token.")),
        };
        if !matches!(node.get("type").and_then(Value::as_str), Some("string" | "integer" | "boolean")) {
            return Err(format!("x-mcp-header on '{where_}' is only allowed on string, integer or boolean properties."));
        }
        let lower = token.to_ascii_lowercase();
        if let Some(prev) = seen.get(&lower) {
            return Err(format!("x-mcp-header '{token}' on '{where_}' duplicates '{prev}'."));
        }
        seen.insert(lower, where_);
        found.insert(path, token.to_string());
    }
    Ok(found)
}

fn value_at<'a>(args: &'a Value, path: &[String]) -> Option<&'a Value> {
    let mut node = args;
    for key in path {
        node = node.as_object()?.get(key)?;
    }
    Some(node)
}

fn render_scalar(v: &Value) -> Option<String> {
    match v {
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) => n.as_i64().filter(|i| i.abs() <= MAX_SAFE_INTEGER).map(|i| i.to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// `Mcp-Param-<Name>` headers for the annotated arguments present in `arguments`.
pub fn param_headers(paths: &HeaderPaths, arguments: &Value) -> Vec<(String, String)> {
    paths
        .iter()
        .filter_map(|(path, token)| {
            let rendered = value_at(arguments, path).and_then(render_scalar)?;
            Some((format!("{PARAM_HEADER_PREFIX}{token}"), encode_value(&rendered)))
        })
        .collect()
}

/// Why the `Mcp-Param-*` headers disagree with the arguments, or `None`. `headers` must be
/// lower-case-keyed.
pub fn check_param_headers(paths: &HeaderPaths, arguments: &Value, headers: &BTreeMap<String, String>) -> Option<String> {
    for (path, token) in paths {
        let name = format!("{PARAM_HEADER_PREFIX}{token}");
        let raw = headers.get(&name.to_ascii_lowercase());
        let value = value_at(arguments, path).filter(|v| !v.is_null());
        let rendered = value.and_then(render_scalar);
        let Some(raw) = raw else {
            if rendered.is_none() {
                continue;
            }
            return Some(format!("{name} header is missing but the body sets '{}'.", path.join(".")));
        };
        if !header_safe(raw) {
            return Some(format!("{name} header contains invalid characters."));
        }
        let Some(decoded) = decode_value(raw) else {
            return Some(format!("{name} header has a malformed Base64 value."));
        };
        let Some(rendered) = rendered else {
            return Some(format!("{name} header is set but the body has no matching value."));
        };
        if let Some(Value::Number(n)) = value {
            let ok = n.as_i64().is_some_and(|i| {
                let d = decoded.strip_suffix(".0").unwrap_or(&decoded);
                d.parse::<i64>().ok() == Some(i)
            });
            if ok {
                continue;
            }
            return Some(format!("{name} header does not match the body."));
        }
        if decoded != rendered {
            return Some(format!("{name} header does not match the body."));
        }
    }
    None
}

/// Standard metadata headers for a modern request body, plus `Mcp-Param-*` for annotated tools.
pub fn metadata_headers(message: &Value, version: &str, tool_headers: &BTreeMap<String, HeaderPaths>) -> Vec<(String, String)> {
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let mut out = vec![(PROTOCOL_VERSION_HEADER.to_string(), version.to_string()), (METHOD_HEADER.to_string(), method.to_string())];
    let name = name_key(method).and_then(|k| params.get(k)).and_then(Value::as_str);
    if let Some(n) = name {
        out.push((NAME_HEADER.to_string(), encode_value(n)));
    }
    if method == "tools/call" {
        if let (Some(n), Some(args)) = (name, params.get("arguments")) {
            if let Some(paths) = tool_headers.get(n) {
                out.extend(param_headers(paths, args));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encode_decode_matches_spec_examples() {
        assert_eq!(encode_value("us-west1"), "us-west1");
        assert_eq!(encode_value("Hello, 世界"), "=?base64?SGVsbG8sIOS4lueVjA==?=");
        assert_eq!(encode_value(" padded "), "=?base64?IHBhZGRlZCA=?=");
        assert_eq!(encode_value("line1\nline2"), "=?base64?bGluZTEKbGluZTI=?=");
        assert_eq!(encode_value("=?base64?literal?="), "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?=");
        for s in ["us-west1", "Hello, 世界", " padded ", "=?base64?literal?=", ""] {
            assert_eq!(decode_value(&encode_value(s)).as_deref(), Some(s));
        }
        assert_eq!(decode_value("=?base64?!!!?="), None);
        assert_eq!(decode_value("plain").as_deref(), Some("plain"));
    }

    #[test]
    fn header_paths_valid_and_invalid() {
        let ok = json!({"type":"object","properties":{
            "region":{"type":"string","x-mcp-header":"Region"},
            "opts":{"type":"object","properties":{"n":{"type":"integer","x-mcp-header":"N"}}}}});
        let p = header_paths(&ok).unwrap();
        assert_eq!(p.get(&vec!["region".to_string()]).map(String::as_str), Some("Region"));
        assert_eq!(p.get(&vec!["opts".to_string(), "n".to_string()]).map(String::as_str), Some("N"));
        let number = json!({"type":"object","properties":{"x":{"type":"number","x-mcp-header":"X"}}});
        assert!(header_paths(&number).is_err());
        let dup = json!({"type":"object","properties":{"a":{"type":"string","x-mcp-header":"Q"},"b":{"type":"string","x-mcp-header":"q"}}});
        assert!(header_paths(&dup).is_err());
        let nested = json!({"type":"object","properties":{"a":{"type":"array","items":{"type":"string","x-mcp-header":"Q"}}}});
        assert!(header_paths(&nested).is_err());
        let bad_tok = json!({"type":"object","properties":{"a":{"type":"string","x-mcp-header":"b c"}}});
        assert!(header_paths(&bad_tok).is_err());
    }

    #[test]
    fn param_headers_and_checks() {
        let schema = json!({"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"},"n":{"type":"integer","x-mcp-header":"N"}}});
        let paths = header_paths(&schema).unwrap();
        let args = json!({"region":"Zürich","n":42,"query":"x"});
        let hs = param_headers(&paths, &args);
        assert_eq!(hs.len(), 2);
        let map: BTreeMap<String, String> = hs.iter().map(|(k, v)| (k.to_ascii_lowercase(), v.clone())).collect();
        assert!(map["mcp-param-region"].starts_with("=?base64?"));
        assert_eq!(check_param_headers(&paths, &args, &map), None);
        let mut missing = map.clone();
        missing.remove("mcp-param-n");
        assert!(check_param_headers(&paths, &args, &missing).unwrap().contains("missing"));
        let mut float = map.clone();
        float.insert("mcp-param-n".into(), "42.0".into());
        assert_eq!(check_param_headers(&paths, &args, &float), None);
        float.insert("mcp-param-n".into(), "43".into());
        assert!(check_param_headers(&paths, &args, &float).is_some());
        // absent argument: no header expected
        assert_eq!(check_param_headers(&paths, &json!({}), &BTreeMap::new()), None);
    }

    #[test]
    fn metadata_headers_for_tool_call() {
        let msg = json!({"method":"tools/call","params":{"name":"t","arguments":{"region":"eu"}}});
        let mut th = BTreeMap::new();
        th.insert("t".to_string(), header_paths(&json!({"type":"object","properties":{"region":{"type":"string","x-mcp-header":"Region"}}})).unwrap());
        let hs = metadata_headers(&msg, "2026-07-28", &th);
        assert!(hs.contains(&("Mcp-Method".into(), "tools/call".into())));
        assert!(hs.contains(&("Mcp-Name".into(), "t".into())));
        assert!(hs.contains(&("Mcp-Param-Region".into(), "eu".into())));
        assert!(hs.contains(&("MCP-Protocol-Version".into(), "2026-07-28".into())));
    }
}
