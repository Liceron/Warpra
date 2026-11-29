//! Canonical JSON and digests (port of `nexura_agents.contracts.canonical`).
//!
//! Keys sorted lexicographically, compact separators, UTF-8 without escaping non-ASCII,
//! non-finite numbers rejected (serde_json cannot hold them anyway).

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::Result;

fn normalize(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), normalize(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(normalize).collect()),
        other => other.clone(),
    }
}

/// Write a value with sorted keys and Python-compatible float formatting.
fn write_canonical(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                // Python json.dumps writes floats via repr(): 1.0 -> "1.0", 1e-07 -> "1e-07".
                out.push_str(&python_float_repr(f));
            }
        }
        Value::String(s) => out.push_str(&serde_json::to_string(s).expect("string serializes")),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("key serializes"));
                out.push(':');
                write_canonical(&m[*k], out);
            }
            out.push('}');
        }
    }
}

/// Python `repr(float)` formatting (shortest round-trip, with exponent rules of CPython).
pub fn python_float_repr(f: f64) -> String {
    if f == f.trunc() && f.abs() < 1e16 {
        return format!("{f:.1}");
    }
    // Rust `{}` gives the shortest round-trip digits without exponent; CPython switches to
    // exponent notation when exp < -4 or exp >= 16.
    let s = format!("{f:e}"); // e.g. 1.5e-7
    let (mant, exp) = s.split_once('e').expect("exp format");
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        format!("{f}")
    }
}

/// Canonical JSON string of any serializable value.
pub fn canonical_json<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let v = serde_json::to_value(value)?;
    let mut s = String::new();
    write_canonical(&normalize(&v), &mut s);
    Ok(s)
}

/// SHA-256 hex digest of the canonical JSON.
pub fn canonical_digest<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let s = canonical_json(value)?;
    Ok(sha256_hex(s.as_bytes()))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sorted_compact_unicode() {
        let s = canonical_json(&json!({"b": 1, "a": {"z": "é", "y": [1, 2.5]}})).unwrap();
        assert_eq!(s, r#"{"a":{"y":[1,2.5],"z":"é"},"b":1}"#);
    }

    #[test]
    fn digest_matches_python() {
        // python: hashlib.sha256(json.dumps({"tool":"refund","arguments":{"amount":10}},
        //   sort_keys=True, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()
        let s = canonical_json(&json!({"tool": "refund", "arguments": {"amount": 10}})).unwrap();
        assert_eq!(s, r#"{"arguments":{"amount":10},"tool":"refund"}"#);
        assert_eq!(canonical_digest(&json!({"a":1})).unwrap(), sha256_hex(br#"{"a":1}"#));
    }

    #[test]
    fn float_repr() {
        assert_eq!(python_float_repr(1.0), "1.0");
        assert_eq!(python_float_repr(0.1), "0.1");
        assert_eq!(python_float_repr(1.5e-7), "1.5e-07");
        assert_eq!(python_float_repr(1e20), "1e+20");
    }
}
