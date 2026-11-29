//! Explicit JSON projections, bounded table rows and log windows (Python `context/projector.py`).

use std::collections::BTreeSet;

use serde_json::{json, Map, Value};

use super::errors::ContextError;
use super::models::ContextContent;
use super::pyfmt::{json_dumps, splitlines};

const PROTECTED_KEYS: &[&str] = &[
    "id", "uuid", "run_id", "node_id", "tool_call_id", "approval_id", "effect_id", "amount", "amount_usd", "price", "cost", "total", "balance", "recipient",
    "sender", "status", "error",
];

fn is_protected_key(key: &str, custom: Option<&BTreeSet<String>>) -> bool {
    if custom.is_some_and(|c| c.contains(key)) {
        return true;
    }
    let lower = key.to_lowercase();
    PROTECTED_KEYS.contains(&lower.as_str()) || ["_id", "_amount", "_usd", "_total"].iter().any(|s| lower.ends_with(s))
}

/// Project structured JSON, keeping the keys in `projection_spec` and every protected key
/// (`id`, `*_id`, amounts, `status`, `error`, ... and `protected_keys`). `None` keeps all
/// fields. A JSON string starting with `{` or `[` is parsed, projected and serialized again;
/// malformed JSON is returned verbatim, or fails with
/// [`ContextError::MalformedStructuredData`] when `allow_malformed` is false.
pub fn project_json(
    payload: &Value,
    projection_spec: Option<&[String]>,
    protected_keys: Option<&BTreeSet<String>>,
    allow_malformed: bool,
) -> Result<Value, ContextError> {
    let Some(spec) = projection_spec else { return Ok(payload.clone()) };
    match payload {
        Value::String(s) => {
            let t = s.trim();
            if t.starts_with('{') || t.starts_with('[') {
                match serde_json::from_str::<Value>(t) {
                    Ok(parsed) => {
                        let projected = project_json(&parsed, Some(spec), protected_keys, allow_malformed)?;
                        Ok(Value::String(json_dumps(&projected, None, true)))
                    }
                    Err(e) if !allow_malformed => Err(ContextError::MalformedStructuredData(format!("Malformed JSON payload cannot be projected: {e}"))),
                    Err(_) => Ok(payload.clone()),
                }
            } else {
                Ok(payload.clone())
            }
        }
        Value::Object(m) => {
            let out: Map<String, Value> = m.iter().filter(|(k, _)| spec.iter().any(|s| s == *k) || is_protected_key(k, protected_keys)).map(|(k, v)| (k.clone(), v.clone())).collect();
            Ok(Value::Object(out))
        }
        Value::Array(a) => a.iter().map(|i| project_json(i, Some(spec), protected_keys, allow_malformed)).collect::<Result<Vec<_>, _>>().map(Value::Array),
        other => Ok(other.clone()),
    }
}

/// Bound table rows with an explicit marker. Accepts JSON rows (a list of objects) or text
/// (markdown or delimited). Returns `(text, included_rows, omitted_rows)`.
pub fn compact_table(content: impl Into<ContextContent>, max_rows: usize) -> (String, usize, usize) {
    let content: ContextContent = content.into();
    if let ContextContent::Json(Value::Array(rows)) = &content {
        let total = rows.len();
        if total <= max_rows {
            return (json_dumps(&Value::Array(rows.clone()), Some(2), true), total, 0);
        }
        let omitted = total - max_rows;
        let mut kept: Vec<Value> = rows[..max_rows].to_vec();
        kept.push(json!({"_table_summary": format!("[Table compacted: {max_rows} of {total} items included; {omitted} omitted by policy]")}));
        return (json_dumps(&Value::Array(kept), Some(2), true), max_rows, omitted);
    }
    let text = content.text();
    let lines = splitlines(&text);
    if lines.len() <= 2 {
        return (text.clone(), lines.len(), 0);
    }
    let is_markdown = lines.iter().take(3).any(|l| l.contains('|'));
    let (header, data): (Vec<&str>, Vec<&str>) = if is_markdown {
        let mut h = Vec::new();
        let mut d = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            if i < 2 && l.contains('|') {
                h.push(*l);
            } else {
                d.push(*l);
            }
        }
        (h, d)
    } else {
        (vec![lines[0]], lines[1..].to_vec())
    };
    let total = data.len();
    if total <= max_rows {
        return (text.clone(), total, 0);
    }
    let omitted = total - max_rows;
    let marker = format!("[Table compacted: {max_rows} of {total} rows included; {omitted} omitted by policy]");
    let mut out: Vec<&str> = header;
    out.extend(&data[..max_rows]);
    out.push(&marker);
    (out.join("\n"), max_rows, omitted)
}

/// Keep the latest `max_lines` log lines behind an explicit marker. Returns
/// `(text, included_lines, omitted_lines)`; short logs are returned verbatim.
pub fn bound_logs(log_text: &str, max_lines: usize) -> (String, usize, usize) {
    let lines = splitlines(log_text);
    let total = lines.len();
    if total <= max_lines {
        return (log_text.to_string(), total, 0);
    }
    let omitted = total - max_lines;
    let marker = format!("[Logs bounded: latest {max_lines} lines preserved; {omitted} earlier lines omitted by policy]");
    (format!("{marker}\n{}", lines[omitted..].join("\n")), max_lines, omitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(keys: &[&str]) -> Vec<String> {
        keys.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn unreferenced_fields_kept_without_spec() {
        let raw = json!({"account_id": "acc_111", "unreferenced_custom_tag": "x"});
        assert_eq!(project_json(&raw, None, None, true).unwrap(), raw);
    }

    #[test]
    fn projection_preserves_protected_keys() {
        let raw = json!({"internal_debug_trace": "0xDEAD", "scratchpad": "n", "user_id": "u", "amount_usd": 250.75, "allowed_field": "s", "custom_k": 1});
        let keep: BTreeSet<String> = ["custom_k".to_string()].into();
        let out = project_json(&raw, Some(&spec(&["allowed_field"])), Some(&keep), true).unwrap();
        let m = out.as_object().unwrap();
        for k in ["allowed_field", "user_id", "amount_usd", "custom_k"] {
            assert!(m.contains_key(k), "{k}");
        }
        assert!(!m.contains_key("internal_debug_trace") && !m.contains_key("scratchpad"));
    }

    #[test]
    fn projection_handles_strings_and_lists() {
        let out = project_json(&json!("{\"a\": 1, \"b\": 2, \"status\": \"ok\"}"), Some(&spec(&["a"])), None, true).unwrap();
        let parsed: Value = serde_json::from_str(out.as_str().unwrap()).unwrap();
        assert_eq!(parsed, json!({"a": 1, "status": "ok"}));
        let out = project_json(&json!([{"a": 1, "z": 2}]), Some(&spec(&["a"])), None, true).unwrap();
        assert_eq!(out, json!([{"a": 1}]));
        assert_eq!(project_json(&json!("plain text"), Some(&spec(&["a"])), None, true).unwrap(), json!("plain text"));
    }

    #[test]
    fn malformed_json_is_verbatim_or_strict_error() {
        let bad = json!("{\"user_id\": \"usr_1\", \"broken: json, ");
        assert_eq!(project_json(&bad, Some(&spec(&["user_id"])), None, true).unwrap(), bad);
        let err = project_json(&bad, Some(&spec(&["user_id"])), None, false).unwrap_err();
        assert!(matches!(err, ContextError::MalformedStructuredData(_)));
    }

    #[test]
    fn markdown_table_compaction() {
        let mut t = String::from("| col1 | col2 |\n|---|---|\n");
        t.push_str(&(0..20).map(|i| format!("| val_{i} | num_{i} |")).collect::<Vec<_>>().join("\n"));
        let (out, kept, omitted) = compact_table(t.as_str(), 5);
        assert_eq!((kept, omitted), (5, 15));
        assert!(out.contains("[Table compacted: 5 of 20 rows included; 15 omitted by policy]"));
        assert!(out.contains("| val_0 | num_0 |") && out.contains("| val_4 | num_4 |") && !out.contains("| val_19 | num_19 |"));
        assert!(out.starts_with("| col1 | col2 |\n|---|---|\n"));
    }

    #[test]
    fn json_and_plain_table_compaction() {
        let rows = Value::Array((0..10).map(|i| json!({"id": i})).collect());
        let (out, kept, omitted) = compact_table(rows.clone(), 3);
        assert_eq!((kept, omitted), (3, 7));
        assert!(out.contains("[Table compacted: 3 of 10 items included; 7 omitted by policy]"));
        let (_, k, o) = compact_table(rows, 50);
        assert_eq!((k, o), (10, 0));
        let csv = "h1,h2\n1,2\n3,4\n5,6";
        let (out, k, o) = compact_table(csv, 2);
        assert_eq!((k, o), (2, 1));
        assert_eq!(out, "h1,h2\n1,2\n3,4\n[Table compacted: 2 of 3 rows included; 1 omitted by policy]");
        assert_eq!(compact_table("a\nb", 1), ("a\nb".to_string(), 2, 0));
    }

    #[test]
    fn log_bounding() {
        let logs = (0..50).map(|i| format!("2026-10-07 12:00:{i:02} INFO step {i}")).collect::<Vec<_>>().join("\n");
        let (out, kept, omitted) = bound_logs(&logs, 10);
        assert_eq!((kept, omitted), (10, 40));
        assert!(out.starts_with("[Logs bounded: latest 10 lines preserved; 40 earlier lines omitted by policy]\n"));
        assert!(out.contains("step 49") && !out.contains("step 0\n") && !out.contains("INFO step 0"));
        assert_eq!(bound_logs("a\nb", 5), ("a\nb".to_string(), 2, 0));
    }
}
