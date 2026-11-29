//! Wire conventions shared by every route (spec 2.1 / 2.2): ids, timestamps, JSON helpers and query parsing.

use std::collections::BTreeMap;

use chrono::{DateTime, NaiveDateTime, SecondsFormat, Utc};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::error::ApiError;

/// Namespace of default assistant ids (spec 4.1), as written in the spec (not a `Uuid::NAMESPACE_*` constant).
pub const DEFAULT_ASSISTANT_NAMESPACE: &str = "6ba7b821-9dad-11d1-80b4-00c04fd430c8";

/// `uuid5(DEFAULT_ASSISTANT_NAMESPACE, graph_id)`: the id of a graph's default assistant.
pub fn default_assistant_id(graph_id: &str) -> Uuid {
    let ns = Uuid::parse_str(DEFAULT_ASSISTANT_NAMESPACE).expect("valid namespace literal");
    Uuid::new_v5(&ns, graph_id.as_bytes())
}

/// Current time truncated to microseconds (the precision of every backend).
pub fn now() -> DateTime<Utc> {
    trunc_micros(Utc::now())
}

/// Drop sub-microsecond precision.
pub fn trunc_micros(t: DateTime<Utc>) -> DateTime<Utc> {
    DateTime::from_timestamp_micros(t.timestamp_micros()).unwrap_or(t)
}

/// RFC 3339 with microseconds and a `+00:00` offset (`2024-07-25T15:35:42.598503+00:00`).
pub fn fmt_ts(t: &DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::Micros, false)
}

/// Lenient timestamp parsing: any RFC 3339 offset, `Z`, or a naive time taken as UTC.
pub fn parse_ts(s: &str) -> Option<DateTime<Utc>> {
    if let Ok(t) = DateTime::parse_from_rfc3339(s.trim()) {
        return Some(trunc_micros(t.with_timezone(&Utc)));
    }
    for f in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"] {
        if let Ok(n) = NaiveDateTime::parse_from_str(s.trim(), f) {
            return Some(trunc_micros(n.and_utc()));
        }
    }
    None
}

/// Parse a client-supplied id (any UUID version) or answer 422 `invalid_uuid` naming `param`.
pub fn parse_uuid(param: &str, s: &str) -> Result<Uuid, ApiError> {
    Uuid::parse_str(s).map_err(|_| ApiError::invalid_uuid(param))
}

/// Graph ids: `^[A-Za-z0-9_.-]{1,128}$` (spec 4.1).
pub fn is_valid_graph_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Recursive JSON containment (Postgres `@>` semantics): objects contain the filter's keys with
/// contained values, arrays contain every element of the filter array, scalars are equal.
pub fn json_contains(doc: &Value, filter: &Value) -> bool {
    match (doc, filter) {
        (Value::Object(d), Value::Object(f)) => f.iter().all(|(k, fv)| d.get(k).is_some_and(|dv| json_contains(dv, fv))),
        (Value::Array(d), Value::Array(f)) => f.iter().all(|fv| d.iter().any(|dv| json_contains(dv, fv))),
        (Value::Array(d), scalar) if !scalar.is_object() && !scalar.is_array() => d.iter().any(|dv| dv == scalar),
        (a, b) => a == b,
    }
}

/// Shallow metadata merge: keys of `patch` replace existing ones, a `null` value removes the key.
pub fn merge_metadata(base: &mut Map<String, Value>, patch: &Map<String, Value>) {
    for (k, v) in patch {
        if v.is_null() {
            base.remove(k);
        } else {
            base.insert(k.clone(), v.clone());
        }
    }
}

/// An object value (`{}` for anything else).
pub fn obj(v: Option<&Value>) -> Map<String, Value> {
    v.and_then(Value::as_object).cloned().unwrap_or_default()
}

/// Keep only `fields` of a JSON object (spec 4.5 `select`).
pub fn project(v: Value, fields: &[String]) -> Value {
    match v {
        Value::Object(o) => Value::Object(o.into_iter().filter(|(k, _)| fields.iter().any(|f| f == k)).collect()),
        other => other,
    }
}

/// Resolve a dot path (`values.messages.-1.content`): integer segments index arrays, negative from the end.
pub fn dot_path<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cur = v;
    for seg in path.split('.') {
        cur = match cur {
            Value::Object(o) => o.get(seg)?,
            Value::Array(a) => {
                let i: i64 = seg.parse().ok()?;
                let idx = if i < 0 { a.len() as i64 + i } else { i };
                if idx < 0 {
                    return None;
                }
                a.get(idx as usize)?
            }
            _ => return None,
        };
    }
    Some(cur)
}

/// Parsed query string (spec 2.2): repeated keys form lists; empty values count as absent.
#[derive(Debug, Clone, Default)]
pub struct QueryParams {
    map: BTreeMap<String, Vec<String>>,
}

impl QueryParams {
    /// Parse a raw query string (percent-decoded once).
    pub fn parse(raw: Option<&str>) -> Self {
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if let Some(q) = raw {
            for (k, v) in url::form_urlencoded::parse(q.as_bytes()) {
                if v.is_empty() {
                    continue;
                }
                map.entry(k.into_owned()).or_default().push(v.into_owned());
            }
        }
        QueryParams { map }
    }
    /// The first value of `key`.
    pub fn first(&self, key: &str) -> Option<&str> {
        self.map.get(key).and_then(|v| v.first()).map(String::as_str)
    }
    /// Every value of `key`; with `split_commas`, single values are also split on `,`.
    pub fn list(&self, key: &str, split_commas: bool) -> Vec<String> {
        let mut out = Vec::new();
        for v in self.map.get(key).into_iter().flatten() {
            if split_commas {
                out.extend(v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from));
            } else {
                out.push(v.clone());
            }
        }
        out
    }
    /// A boolean (`true|false|1|0`, case-insensitive); 422 otherwise.
    pub fn bool(&self, key: &str) -> Result<Option<bool>, ApiError> {
        match self.first(key) {
            None => Ok(None),
            Some(s) => match s.to_ascii_lowercase().as_str() {
                "true" | "1" => Ok(Some(true)),
                "false" | "0" => Ok(Some(false)),
                _ => Err(ApiError::invalid_field(key, format!("{key} must be a boolean"))),
            },
        }
    }
    /// A decimal integer; 422 otherwise.
    pub fn int(&self, key: &str) -> Result<Option<i64>, ApiError> {
        match self.first(key) {
            None => Ok(None),
            Some(s) => s.trim().parse::<i64>().map(Some).map_err(|_| ApiError::invalid_field(key, format!("{key} must be an integer"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_assistant_uuid5_matches_python() {
        assert_eq!(default_assistant_id("agent").to_string(), "fe096781-5601-53d2-b2f6-0d3403f7e9ca");
    }

    #[test]
    fn timestamp_format_and_parse() {
        let t = parse_ts("2024-07-25T15:35:42.598503Z").unwrap();
        assert_eq!(fmt_ts(&t), "2024-07-25T15:35:42.598503+00:00");
        assert_eq!(fmt_ts(&parse_ts("2024-07-25T17:35:42.598503+02:00").unwrap()), "2024-07-25T15:35:42.598503+00:00");
        assert_eq!(fmt_ts(&parse_ts("2024-07-25T15:35:42").unwrap()), "2024-07-25T15:35:42.000000+00:00");
        assert!(parse_ts("nope").is_none());
        let re = regex::Regex::new(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00$").unwrap();
        assert!(re.is_match(&fmt_ts(&now())));
    }

    #[test]
    fn containment() {
        let d = json!({"a": 1, "b": {"c": [1, 2, {"x": 1, "y": 2}]}, "s": "t"});
        assert!(json_contains(&d, &json!({})));
        assert!(json_contains(&d, &json!({"a": 1})));
        assert!(json_contains(&d, &json!({"b": {"c": [2]}})));
        assert!(json_contains(&d, &json!({"b": {"c": [{"x": 1}]}})));
        assert!(!json_contains(&d, &json!({"a": 2})));
        assert!(!json_contains(&d, &json!({"z": null})));
    }

    #[test]
    fn metadata_merge_and_paths() {
        let mut m = obj(Some(&json!({"a": 1, "b": 2})));
        merge_metadata(&mut m, &obj(Some(&json!({"b": null, "c": 3}))));
        assert_eq!(Value::Object(m), json!({"a": 1, "c": 3}));
        let v = json!({"values": {"messages": [{"content": "a"}, {"content": "b"}]}});
        assert_eq!(dot_path(&v, "values.messages.-1.content"), Some(&json!("b")));
        assert_eq!(dot_path(&v, "values.messages.0.content"), Some(&json!("a")));
        assert_eq!(dot_path(&v, "values.messages.5"), None);
        assert_eq!(project(json!({"a": 1, "b": 2}), &["b".into()]), json!({"b": 2}));
    }

    #[test]
    fn query_parsing() {
        let q = QueryParams::parse(Some("select=a&select=b,c&include=x,y&wait=1&flag=TRUE&empty=&n=5&bad=x"));
        assert_eq!(q.list("select", true), vec!["a", "b", "c"]);
        assert_eq!(q.list("select", false), vec!["a", "b,c"]);
        assert_eq!(q.list("include", true), vec!["x", "y"]);
        assert_eq!(q.bool("wait").unwrap(), Some(true));
        assert_eq!(q.bool("flag").unwrap(), Some(true));
        assert_eq!(q.first("empty"), None);
        assert_eq!(q.int("n").unwrap(), Some(5));
        assert!(q.int("bad").is_err());
        assert!(q.bool("bad").is_err());
        assert!(parse_uuid("thread_id", "..").is_err());
        assert!(is_valid_graph_id("agent.v2-x_1") && !is_valid_graph_id("a/b") && !is_valid_graph_id(""));
    }
}
