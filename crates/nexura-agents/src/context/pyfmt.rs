//! Python-compatible text helpers: `str()` / `repr()` of JSON values, `json.dumps`, `splitlines`.
//!
//! The context selector estimates tokens and builds previews from the text Python's `str(...)`
//! produces, so the same inputs give the same numbers here.

use serde_json::Value;

/// Python `repr(str)`.
fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr()` of a JSON value (`None`, `True`, single-quoted strings, `{'k': v}`).
pub(crate) fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => repr_str(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", repr_str(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// Python `str()` of a JSON value (strings are not quoted).
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn escape_json(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && !c.is_ascii() => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dump(v: &Value, indent: Option<usize>, level: usize, ensure_ascii: bool, out: &mut String) {
    let (nl, pad_in, pad_out) = match indent {
        Some(n) => ("\n".to_string(), " ".repeat(n * (level + 1)), " ".repeat(n * level)),
        None => (String::new(), String::new(), String::new()),
    };
    let sep = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            out.push_str(&nl);
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                    out.push_str(&nl);
                }
                out.push_str(&pad_in);
                dump(item, indent, level + 1, ensure_ascii, out);
            }
            out.push_str(&nl);
            out.push_str(&pad_out);
            out.push(']');
        }
        Value::Object(m) if !m.is_empty() => {
            out.push('{');
            out.push_str(&nl);
            for (i, (k, item)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(sep);
                    out.push_str(&nl);
                }
                out.push_str(&pad_in);
                escape_json(k, ensure_ascii, out);
                out.push_str(": ");
                dump(item, indent, level + 1, ensure_ascii, out);
            }
            out.push_str(&nl);
            out.push_str(&pad_out);
            out.push('}');
        }
        Value::String(s) => escape_json(s, ensure_ascii, out),
        other => out.push_str(&other.to_string()),
    }
}

/// Python `json.dumps(value, indent=indent, ensure_ascii=ensure_ascii)`.
pub(crate) fn json_dumps(v: &Value, indent: Option<usize>, ensure_ascii: bool) -> String {
    let mut out = String::new();
    dump(v, indent, 0, ensure_ascii, &mut out);
    out
}

/// Python `str.splitlines()` (no trailing empty line, splits on the Unicode line boundaries).
pub(crate) fn splitlines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let is_break = matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
        if !is_break {
            continue;
        }
        lines.push(&s[start..i]);
        let mut end = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = chars.peek() {
                chars.next();
                end = j + 1;
            }
        }
        start = end;
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// First `n` characters (Python slices count code points, not bytes).
pub(crate) fn take_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repr_matches_python() {
        assert_eq!(py_repr(&json!({"a": 1, "b": [true, null, "x'y"]})), "{'a': 1, 'b': [True, None, \"x'y\"]}");
        assert_eq!(py_str(&json!("plain")), "plain");
    }

    #[test]
    fn dumps_matches_python() {
        let v = json!([{"a": "é"}, 2]);
        assert_eq!(json_dumps(&v, Some(2), true), "[\n  {\n    \"a\": \"\\u00e9\"\n  },\n  2\n]");
        assert_eq!(json_dumps(&json!({"a": [1, 2]}), None, true), "{\"a\": [1, 2]}");
        assert_eq!(json_dumps(&json!([]), Some(2), true), "[]");
        assert_eq!(json_dumps(&json!("é😀"), None, false), "\"é😀\"");
        assert_eq!(json_dumps(&json!("😀"), None, true), "\"\\ud83d\\ude00\"");
    }

    #[test]
    fn splitlines_and_slices() {
        assert_eq!(splitlines("a\nb\r\nc\n"), vec!["a", "b", "c"]);
        assert_eq!(splitlines("a\n\nb"), vec!["a", "", "b"]);
        assert!(splitlines("").is_empty());
        assert_eq!(take_chars("héllo", 2), "hé");
        assert_eq!(take_chars("hi", 9), "hi");
        assert!(truthy(&json!("x")) && !truthy(&json!(0)) && !truthy(&json!([])));
    }
}
