//! Text extraction at embedding field paths, filters and similarity helpers shared by the store.

use warpra::GraphError;
use serde_json::{Map, Value};

fn tokenize(path: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_br = false;
    for ch in path.chars() {
        match ch {
            '[' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                in_br = true;
                cur.push('[');
            }
            ']' => {
                cur.push(']');
                out.push(std::mem::take(&mut cur));
                in_br = false;
            }
            '.' if !in_br => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn sorted_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys.iter().map(|k| format!("{}:{}", serde_json::to_string(k).unwrap_or_default(), sorted_json(&m[*k]))).collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(sorted_json).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

fn leaf_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        other => Some(sorted_json(other)),
    }
}

/// Texts found at `path` (`$`, `a.b`, `[0]`, `[-1]`, `[*]`, `*`) inside `value`.
pub fn texts_at_path(value: &Value, path: &str) -> Vec<String> {
    if path == "$" {
        return vec![sorted_json(value)];
    }
    let mut cur: Vec<&Value> = vec![value];
    for tok in tokenize(path) {
        let mut next: Vec<&Value> = Vec::new();
        for v in cur {
            if tok == "[*]" || tok == "*" {
                match v {
                    Value::Array(a) => next.extend(a.iter()),
                    Value::Object(m) => next.extend(m.values()),
                    _ => {}
                }
            } else if let Some(idx) = tok.strip_prefix('[').and_then(|t| t.strip_suffix(']')).and_then(|t| t.parse::<i64>().ok()) {
                if let Value::Array(a) = v {
                    let i = if idx < 0 { a.len() as i64 + idx } else { idx };
                    if i >= 0 {
                        if let Some(x) = a.get(i as usize) {
                            next.push(x);
                        }
                    }
                }
            } else if let Value::Object(m) = v {
                if let Some(x) = m.get(&tok) {
                    next.push(x);
                }
            }
        }
        cur = next;
    }
    cur.into_iter().filter_map(leaf_text).collect()
}

/// Field names and texts to embed for `fields` (several hits for one path become `path.i`).
pub fn embedding_texts(value: &Value, fields: &[String]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for f in fields {
        let found = texts_at_path(value, f);
        if found.len() > 1 {
            for (i, t) in found.into_iter().enumerate() {
                out.push((format!("{f}.{i}"), t));
            }
        } else if let Some(t) = found.into_iter().next() {
            out.push((f.clone(), t));
        }
    }
    out
}

/// Cosine similarity (0 for zero vectors).
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// Little-endian bytes of an embedding.
pub fn vec_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Inverse of [`vec_to_bytes`].
pub fn bytes_to_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn compare(iv: &Value, fv: &Value) -> Result<bool, GraphError> {
    match fv {
        Value::Object(m) if m.keys().any(|k| k.starts_with('$')) => {
            for (op, operand) in m {
                let num = |v: &Value| v.as_f64();
                let ok = match op.as_str() {
                    "$eq" => iv == operand,
                    "$ne" => iv != operand,
                    "$gt" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a > b),
                    "$gte" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a >= b),
                    "$lt" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a < b),
                    "$lte" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a <= b),
                    other => return Err(GraphError::Store(format!("Unsupported operator: {other}"))),
                };
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Value::Object(m) => {
            let Value::Object(iobj) = iv else { return Ok(false) };
            for (k, f) in m {
                if !compare(iobj.get(k).unwrap_or(&Value::Null), f)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Value::Array(a) => {
            let Value::Array(ia) = iv else { return Ok(false) };
            if ia.len() != a.len() {
                return Ok(false);
            }
            for (x, y) in ia.iter().zip(a) {
                if !compare(x, y)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        scalar => Ok(iv == scalar),
    }
}

/// Store filter semantics (equality, nested dict / list match, `$eq $ne $gt $gte $lt $lte`).
pub fn matches_filter(value: &Value, filter: &Map<String, Value>) -> Result<bool, GraphError> {
    for (k, fv) in filter {
        if !compare(value.get(k).unwrap_or(&Value::Null), fv)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `*`-wildcard prefix / suffix match of a namespace.
pub fn does_match(ns: &[String], path: &[String], suffix: bool) -> bool {
    if ns.len() < path.len() {
        return false;
    }
    let part = if suffix { &ns[ns.len() - path.len()..] } else { &ns[..path.len()] };
    part.iter().zip(path).all(|(a, b)| b == "*" || a == b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn path_extraction() {
        let v = json!({"a": {"b": ["x", "y"]}, "n": 3});
        assert_eq!(texts_at_path(&v, "a.b[*]"), vec!["x", "y"]);
        assert_eq!(texts_at_path(&v, "a.b[-1]"), vec!["y"]);
        assert_eq!(texts_at_path(&v, "n"), vec!["3"]);
        assert_eq!(texts_at_path(&v, "$"), vec![r#"{"a":{"b":["x","y"]},"n":3}"#]);
        assert_eq!(embedding_texts(&v, &["a.b[*]".into()]), vec![("a.b[*].0".to_string(), "x".to_string()), ("a.b[*].1".to_string(), "y".to_string())]);
    }

    #[test]
    fn bytes_roundtrip_and_cosine() {
        let v = vec![1.0f32, -2.5, 0.0];
        assert_eq!(bytes_to_vec(&vec_to_bytes(&v)), v);
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn filters() {
        let v = json!({"age": 30, "meta": {"c": "u"}, "t": [1, 2]});
        let f = |x: Value| x.as_object().cloned().unwrap();
        assert!(matches_filter(&v, &f(json!({"age": {"$gte": 30, "$lt": 31}}))).unwrap());
        assert!(!matches_filter(&v, &f(json!({"age": {"$ne": 30}}))).unwrap());
        assert!(matches_filter(&v, &f(json!({"meta": {"c": "u"}, "t": [1, 2]}))).unwrap());
        assert!(matches_filter(&v, &f(json!({"age": {"$bad": 1}}))).is_err());
    }
}
