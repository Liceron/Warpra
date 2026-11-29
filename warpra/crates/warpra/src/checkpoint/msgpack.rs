//! Decode-only reader for the `JsonPlusSerializer` msgpack format written by Python LangGraph.
//!
//! Python writes `("msgpack", bytes)` pairs where `bytes` is `ormsgpack.packb(obj, default=...)`.
//! Plain values are plain msgpack; everything else is a msgpack *extension* whose payload is itself
//! a msgpack tuple:
//!
//! | ext | meaning | payload tuple |
//! |-----|---------|---------------|
//! | 0 | constructor, single arg | `(module, name, arg)` |
//! | 1 | constructor, positional args | `(module, name, args)` |
//! | 2 | constructor, keyword args | `(module, name, kwargs)` |
//! | 3 | method call, single arg | `(module, name, arg, method)` |
//! | 4 | pydantic v1 model | `(module, name, dict)` |
//! | 5 | pydantic v2 model | `(module, name, dict, "model_validate_json")` |
//! | 6 | numpy array | `(dtype, shape, order, bytes)` |
//! | 7 | `_DeltaSnapshot` | the snapshot value |
//!
//! Python rebuilds live objects (and so needs the classes importable). A Rust reader has no such
//! classes, so every value is decoded into a [`serde_json::Value`] using these shapes:
//!
//! * **Scalars**: nil -> `null`, bool, ints (`i64`/`u64`), floats, str. NaN/Infinity are an error
//!   (JSON cannot represent them). `bin` -> `{"$bytes": "<base64>"}` (the shape `JsonSerde` uses).
//! * **Maps with non-string keys** (`OPT_NON_STR_KEYS`): keys are stringified (`1` -> `"1"`,
//!   `true` -> `"true"`, `null` -> `"null"`, `1.5` -> `"1.5"`, other keys -> their compact JSON).
//! * **LangChain messages** (pydantic ext 4/5 of `langchain_core.messages.*`): the
//!   `nexura_core::Message` shape `{"role": "user|assistant|system|tool|remove", "content", "id",
//!   "name", "tool_calls": [{"id", "name", "arguments"}], "tool_call_id", "is_error"}`. When the
//!   Python `content` is a list of blocks, `content` is the concatenated text of the text blocks and
//!   the original list is kept as `content_blocks`. Non-empty `additional_kwargs`,
//!   `response_metadata` and `usage_metadata` are carried over under the same keys.
//! * **`Send`**: `{"node", "arg"}` (plus `"timeout"` when set), the shape of [`crate::types::Send`].
//! * **`Interrupt`, dataclasses, namedtuples, pydantic models, `Item`**: the field dict
//!   (`Interrupt` -> `{"value", "id", ...}`, which deserializes into [`crate::types::Interrupt`]).
//! * **`datetime`** -> ISO-8601 string; **`date`** -> `"YYYY-MM-DD"`; **`time`** -> `"HH:MM:SS[.ffffff][+HH:MM]"`;
//!   **`timezone`** -> `"+HH:MM"`; **`timedelta`** -> `[days, seconds, microseconds]`; **`ZoneInfo`** -> key.
//! * **`UUID`** -> hyphenated lowercase string; **`Decimal`**, **IP addresses/networks** -> string;
//!   **`Enum`** -> its value; **`set`/`frozenset`/`deque`** -> array; **`Path`** -> string;
//!   **`re.compile`** -> `{"pattern", "flags"}`.
//! * **numpy arrays** -> `{"$ndarray": {"dtype", "shape", "order", "data": {"$bytes": ...}}}`.
//! * **`_DeltaSnapshot`** -> the wrapped value.
//! * Any other constructor/method ext (a class this reader has no special shape for) -> the
//!   constructor argument(s), the same lossy fallback as Python's own `_msgpack_ext_hook_to_json`.
//! * **Unknown ext codes** (anything outside `0..=7`) -> an error naming the code. A malformed ext
//!   payload is an error too; nothing is silently replaced by `null`.
//!
//! Also handled, as Python does: tags `"null"`, `"empty"` (-> `null`), `"bytes"`/`"bytearray"`
//! (-> `{"$bytes"}`), `"json"` (legacy; `lc` constructor envelopes of messages are revived into the
//! message shape above, other envelopes into their `kwargs`) and `"msgpack"`. `"pickle"` is refused.

use base64::Engine;
use nexura_core::{NexuraError, Result};
use serde_json::{json, Map, Number, Value};

const MAX_DEPTH: usize = 128;

fn err(msg: impl Into<String>) -> NexuraError {
    NexuraError::Serialization(msg.into())
}

fn b64(bytes: &[u8]) -> Value {
    json!({"$bytes": base64::engine::general_purpose::STANDARD.encode(bytes)})
}

/// Decode a `(type_tag, bytes)` pair produced by Python's `JsonPlusSerializer.dumps_typed`.
pub fn loads_typed(tag: &str, bytes: &[u8]) -> Result<Value> {
    match tag {
        "null" | "empty" => Ok(Value::Null),
        "bytes" | "bytearray" => Ok(b64(bytes)),
        "json" => {
            let v: Value = serde_json::from_slice(bytes).map_err(|e| err(format!("invalid json checkpoint blob: {e}")))?;
            Ok(revive_lc(v))
        }
        "msgpack" => decode(bytes),
        "pickle" => Err(err(
            "unsupported serialization type 'pickle': pickled Python checkpoint values cannot be read from Rust \
             (re-save the checkpoint with the default msgpack serializer)",
        )),
        other => Err(err(format!("unsupported serialization type tag '{other}'"))),
    }
}

/// Decode one msgpack document (must consume all of `bytes`).
pub fn decode(bytes: &[u8]) -> Result<Value> {
    let mut r = Reader { buf: bytes, pos: 0 };
    let v = r.value(0)?;
    if r.pos != bytes.len() {
        return Err(err(format!("msgpack: {} trailing byte(s) after the value", bytes.len() - r.pos)));
    }
    Ok(v)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.buf.len()).ok_or_else(|| err("msgpack: unexpected end of data"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn be<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
    fn len(&mut self, width: usize) -> Result<usize> {
        let n = match width {
            1 => u64::from(self.u8()?),
            2 => u64::from(u16::from_be_bytes(self.be()?)),
            _ => u64::from(u32::from_be_bytes(self.be()?)),
        };
        usize::try_from(n).map_err(|_| err("msgpack: length overflow"))
    }
    fn string(&mut self, n: usize) -> Result<String> {
        let b = self.take(n)?;
        std::str::from_utf8(b).map(str::to_owned).map_err(|e| err(format!("msgpack: invalid utf-8 string: {e}")))
    }
    fn float(f: f64) -> Result<Value> {
        Number::from_f64(f).map(Value::Number).ok_or_else(|| err(format!("msgpack: float {f} is not representable in JSON")))
    }
    fn array(&mut self, n: usize, depth: usize) -> Result<Value> {
        let mut out = Vec::with_capacity(n.min(self.buf.len() - self.pos));
        for _ in 0..n {
            out.push(self.value(depth + 1)?);
        }
        Ok(Value::Array(out))
    }
    fn map(&mut self, n: usize, depth: usize) -> Result<Value> {
        let mut out = Map::new();
        for _ in 0..n {
            let k = self.value(depth + 1)?;
            let v = self.value(depth + 1)?;
            out.insert(key_string(k), v);
        }
        Ok(Value::Object(out))
    }
    fn ext(&mut self, n: usize, depth: usize) -> Result<Value> {
        let code = i8::from_be_bytes(self.be()?);
        let data = self.take(n)?;
        if !(0..=7).contains(&code) {
            return Err(err(format!("unsupported msgpack ext type code {code} (LangGraph JsonPlus uses codes 0-7)")));
        }
        let mut inner = Reader { buf: data, pos: 0 };
        let payload = inner.value(depth + 1)?;
        if inner.pos != data.len() {
            return Err(err(format!("msgpack ext {code}: trailing bytes in payload")));
        }
        ext_value(code, payload)
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            return Err(err("msgpack: nesting too deep"));
        }
        let b = self.u8()?;
        match b {
            0x00..=0x7f => Ok(Value::from(b)),
            0x80..=0x8f => self.map(usize::from(b & 0x0f), depth),
            0x90..=0x9f => self.array(usize::from(b & 0x0f), depth),
            0xa0..=0xbf => Ok(Value::String(self.string(usize::from(b & 0x1f))?)),
            0xc0 => Ok(Value::Null),
            0xc1 => Err(err("msgpack: reserved type byte 0xc1")),
            0xc2 => Ok(Value::Bool(false)),
            0xc3 => Ok(Value::Bool(true)),
            0xc4..=0xc6 => {
                let n = self.len(1 << (b - 0xc4))?;
                Ok(b64(self.take(n)?))
            }
            0xc7..=0xc9 => {
                let n = self.len(1 << (b - 0xc7))?;
                self.ext(n, depth)
            }
            0xca => Self::float(f64::from(f32::from_be_bytes(self.be()?))),
            0xcb => Self::float(f64::from_be_bytes(self.be()?)),
            0xcc => Ok(Value::from(self.u8()?)),
            0xcd => Ok(Value::from(u16::from_be_bytes(self.be()?))),
            0xce => Ok(Value::from(u32::from_be_bytes(self.be()?))),
            0xcf => Ok(Value::from(u64::from_be_bytes(self.be()?))),
            0xd0 => Ok(Value::from(i8::from_be_bytes(self.be()?))),
            0xd1 => Ok(Value::from(i16::from_be_bytes(self.be()?))),
            0xd2 => Ok(Value::from(i32::from_be_bytes(self.be()?))),
            0xd3 => Ok(Value::from(i64::from_be_bytes(self.be()?))),
            0xd4..=0xd8 => self.ext(1 << (b - 0xd4), depth),
            0xd9..=0xdb => {
                let n = self.len(1 << (b - 0xd9))?;
                Ok(Value::String(self.string(n)?))
            }
            0xdc => {
                let n = self.len(2)?;
                self.array(n, depth)
            }
            0xdd => {
                let n = self.len(4)?;
                self.array(n, depth)
            }
            0xde => {
                let n = self.len(2)?;
                self.map(n, depth)
            }
            0xdf => {
                let n = self.len(4)?;
                self.map(n, depth)
            }
            0xe0..=0xff => Ok(Value::from(i8::from_be_bytes([b]))),
        }
    }
}

fn key_string(k: Value) -> String {
    match k {
        Value::String(s) => s,
        other => other.to_string(),
    }
}

fn as_pair(code: i8, payload: &Value, min: usize) -> Result<&[Value]> {
    match payload.as_array() {
        Some(a) if a.len() >= min => Ok(a),
        _ => Err(err(format!("msgpack ext {code}: malformed payload (expected a tuple of at least {min} items)"))),
    }
}

fn ext_value(code: i8, payload: Value) -> Result<Value> {
    if code == 7 {
        return Ok(payload);
    }
    if code == 6 {
        let a = as_pair(code, &payload, 4)?;
        return Ok(json!({"$ndarray": {"dtype": a[0], "shape": a[1], "order": a[2], "data": a[3]}}));
    }
    let min = if matches!(code, 3 | 5) { 4 } else { 3 };
    let a = as_pair(code, &payload, min)?;
    let (Some(module), Some(name)) = (a[0].as_str(), a[1].as_str()) else {
        return Err(err(format!("msgpack ext {code}: payload must start with (module, name)")));
    };
    let arg = &a[2];
    if matches!(code, 4 | 5) && is_message_class(module, name) {
        if let Some(d) = arg.as_object() {
            return Ok(message_value(name, d));
        }
    }
    Ok(construct(code, module, name, arg))
}

fn construct(code: i8, module: &str, name: &str, arg: &Value) -> Value {
    match (module, name) {
        ("uuid", "UUID") => match arg.as_str() {
            Some(h) if h.len() == 32 && h.is_ascii() => Value::String(format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])),
            _ => arg.clone(),
        },
        ("langgraph.types", "Send") if code == 1 => match arg.as_array() {
            Some(a) if a.len() >= 2 => {
                let mut m = Map::new();
                m.insert("node".into(), a[0].clone());
                m.insert("arg".into(), a[1].clone());
                if let Some(t) = a.get(2).filter(|t| !t.is_null()) {
                    m.insert("timeout".into(), t.clone());
                }
                Value::Object(m)
            }
            _ => arg.clone(),
        },
        ("datetime", "date") => match int_args(arg).as_deref() {
            Some(&[y, m, d]) => Value::String(format!("{y:04}-{m:02}-{d:02}")),
            _ => arg.clone(),
        },
        ("datetime", "timezone") => match arg.as_array().and_then(|a| a.first()).and_then(int_args) {
            Some(td) if td.len() == 3 => Value::String(format_offset(td[0] * 86_400 + td[1])),
            _ => arg.clone(),
        },
        ("datetime", "time") => match arg.as_object() {
            Some(o) => Value::String(format_time(o)),
            None => arg.clone(),
        },
        (m, n) if m.starts_with("pathlib") && n.ends_with("Path") => match arg.as_array() {
            Some(parts) if parts.iter().all(Value::is_string) => {
                let parts: Vec<&str> = parts.iter().filter_map(Value::as_str).collect();
                Value::String(join_path(&parts, n.contains("Windows")))
            }
            _ => arg.clone(),
        },
        ("re", "compile") => match arg.as_array() {
            Some(a) if a.len() == 2 => json!({"pattern": a[0], "flags": a[1]}),
            _ => arg.clone(),
        },
        _ => arg.clone(),
    }
}

fn int_args(v: &Value) -> Option<Vec<i64>> {
    v.as_array()?.iter().map(Value::as_i64).collect()
}

fn format_offset(total_secs: i64) -> String {
    let sign = if total_secs < 0 { '-' } else { '+' };
    let t = total_secs.abs();
    let (h, m, s) = (t / 3600, (t % 3600) / 60, t % 60);
    if s == 0 {
        format!("{sign}{h:02}:{m:02}")
    } else {
        format!("{sign}{h:02}:{m:02}:{s:02}")
    }
}

fn format_time(o: &Map<String, Value>) -> String {
    let g = |k: &str| o.get(k).and_then(Value::as_i64).unwrap_or(0);
    let mut s = format!("{:02}:{:02}:{:02}", g("hour"), g("minute"), g("second"));
    if g("microsecond") != 0 {
        s.push_str(&format!(".{:06}", g("microsecond")));
    }
    if let Some(tz) = o.get("tzinfo").and_then(Value::as_str) {
        if tz.starts_with('+') || tz.starts_with('-') {
            s.push_str(tz);
        }
    }
    s
}

fn join_path(parts: &[&str], windows: bool) -> String {
    if windows {
        return parts.join("\\");
    }
    match parts.split_first() {
        Some((&"/", rest)) => format!("/{}", rest.join("/")),
        _ => parts.join("/"),
    }
}

// ---- LangChain messages ----

const MESSAGE_CLASSES: [&str; 13] = [
    "HumanMessage",
    "HumanMessageChunk",
    "AIMessage",
    "AIMessageChunk",
    "SystemMessage",
    "SystemMessageChunk",
    "ToolMessage",
    "ToolMessageChunk",
    "FunctionMessage",
    "FunctionMessageChunk",
    "ChatMessage",
    "ChatMessageChunk",
    "RemoveMessage",
];

fn is_message_class(module: &str, name: &str) -> bool {
    (module.starts_with("langchain_core.messages") || module.starts_with("langchain.schema")) && MESSAGE_CLASSES.contains(&name)
}

fn text_of_content(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => Some(s.clone()),
        Value::Array(blocks) => {
            let mut out = String::new();
            for b in blocks {
                match b {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                        if let Some(t) = o.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Map a decoded LangChain message field dict to the `nexura_core::Message` JSON shape.
fn message_value(class: &str, d: &Map<String, Value>) -> Value {
    let base = class.strip_suffix("Chunk").unwrap_or(class);
    let role = match base {
        "HumanMessage" => "user".to_string(),
        "AIMessage" => "assistant".to_string(),
        "SystemMessage" => "system".to_string(),
        "ToolMessage" | "FunctionMessage" => "tool".to_string(),
        "RemoveMessage" => "remove".to_string(),
        _ => d.get("role").and_then(Value::as_str).unwrap_or("user").to_lowercase(),
    };
    let mut m = Map::new();
    m.insert("role".into(), Value::String(role));
    if let Some(c) = d.get("content") {
        if let Some(t) = text_of_content(c) {
            m.insert("content".into(), Value::String(t));
        }
        if c.is_array() {
            m.insert("content_blocks".into(), c.clone());
        }
    }
    for k in ["id", "name"] {
        if let Some(s) = d.get(k).filter(|v| v.is_string()) {
            m.insert(k.into(), s.clone());
        }
    }
    if base == "AIMessage" {
        let calls: Vec<Value> = d
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_object)
                    .map(|c| json!({"id": c.get("id").cloned().unwrap_or(Value::Null), "name": c.get("name").cloned().unwrap_or(Value::Null), "arguments": c.get("args").cloned().unwrap_or_else(|| json!({}))}))
                    .collect()
            })
            .unwrap_or_default();
        if !calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(calls));
        }
    }
    if matches!(base, "ToolMessage") {
        if let Some(s) = d.get("tool_call_id").filter(|v| v.is_string()) {
            m.insert("tool_call_id".into(), s.clone());
        }
        if d.get("status").and_then(Value::as_str) == Some("error") {
            m.insert("is_error".into(), Value::Bool(true));
        }
    }
    for k in ["additional_kwargs", "response_metadata", "usage_metadata"] {
        if let Some(v) = d.get(k) {
            if v.as_object().is_some_and(|o| !o.is_empty()) {
                m.insert(k.into(), v.clone());
            }
        }
    }
    Value::Object(m)
}

/// Revive legacy `lc` constructor envelopes in a `"json"` blob: messages become the message shape,
/// other constructors their `kwargs`.
fn revive_lc(v: Value) -> Value {
    match v {
        Value::Array(a) => Value::Array(a.into_iter().map(revive_lc).collect()),
        Value::Object(o) => {
            let is_ctor = o.get("type").and_then(Value::as_str) == Some("constructor") && matches!(o.get("lc").and_then(Value::as_i64), Some(1 | 2));
            if is_ctor {
                if let (Some(id), Some(kwargs)) = (o.get("id").and_then(Value::as_array), o.get("kwargs").and_then(Value::as_object)) {
                    let ids: Vec<&str> = id.iter().filter_map(Value::as_str).collect();
                    let kwargs: Map<String, Value> = kwargs.iter().map(|(k, v)| (k.clone(), revive_lc(v.clone()))).collect();
                    if let Some(class) = ids.last().filter(|c| MESSAGE_CLASSES.contains(c) && ids.contains(&"messages")) {
                        return message_value(class, &kwargs);
                    }
                    return Value::Object(kwargs);
                }
            }
            Value::Object(o.into_iter().map(|(k, v)| (k, revive_lc(v))).collect())
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext8(code: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xc7, payload.len() as u8, code];
        v.extend_from_slice(payload);
        v
    }

    fn fixstr(s: &str) -> Vec<u8> {
        let mut v = vec![0xa0 | s.len() as u8];
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn scalars_and_containers() {
        assert_eq!(decode(&[0x2a]).unwrap(), json!(42));
        assert_eq!(decode(&[0xf9]).unwrap(), json!(-7));
        assert_eq!(decode(&[0xc0]).unwrap(), Value::Null);
        assert_eq!(decode(&[0xc3]).unwrap(), json!(true));
        assert_eq!(decode(&[0xcb, 0x3f, 0xf8, 0, 0, 0, 0, 0, 0]).unwrap(), json!(1.5));
        assert_eq!(decode(&[0xcf, 0x80, 0, 0, 0, 0, 0, 0, 5]).unwrap(), json!(9_223_372_036_854_775_813u64));
        assert_eq!(decode(&[0x93, 1, 2, 3]).unwrap(), json!([1, 2, 3]));
        // {1: "one"} -> non-string key is stringified
        assert_eq!(decode(&[0x81, 0x01, 0xa3, b'o', b'n', b'e']).unwrap(), json!({"1": "one"}));
        // bin8
        assert_eq!(decode(&[0xc4, 2, 0xff, 0xfe]).unwrap(), json!({"$bytes": "//4="}));
    }

    #[test]
    fn unknown_ext_code_is_an_error_naming_the_code() {
        let bytes = ext8(99, &[0x01]);
        let e = decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("ext type code 99"), "{e}");
        let e = decode(&[0xd4, 0xff, 0x00]).unwrap_err().to_string(); // fixext1, code -1 (msgpack timestamp)
        assert!(e.contains("ext type code -1"), "{e}");
    }

    #[test]
    fn malformed_ext_payload_is_an_error() {
        // ext 0 whose payload is the int 1, not a tuple
        let e = decode(&ext8(0, &[0x01])).unwrap_err().to_string();
        assert!(e.contains("malformed payload"), "{e}");
        // module/name not strings
        let e = decode(&ext8(0, &[0x93, 1, 2, 3])).unwrap_err().to_string();
        assert!(e.contains("(module, name)"), "{e}");
    }

    #[test]
    fn truncated_trailing_and_reserved_bytes_are_errors() {
        assert!(decode(&[0x93, 1, 2]).is_err());
        assert!(decode(&[0xa3, b'a']).is_err());
        assert!(decode(&[0x01, 0x02]).unwrap_err().to_string().contains("trailing"));
        assert!(decode(&[0xc1]).is_err());
        assert!(decode(&[0xa1, 0xff]).is_err()); // invalid utf-8
        assert!(decode(&[0xca, 0x7f, 0x80, 0, 0]).is_err()); // +inf
        assert!(decode(&[]).is_err());
    }

    #[test]
    fn deep_nesting_is_rejected() {
        let mut bytes = vec![0x91; 500];
        bytes.push(0x01);
        assert!(decode(&bytes).unwrap_err().to_string().contains("too deep"));
    }

    #[test]
    fn delta_snapshot_ext_7_unwraps_the_value() {
        assert_eq!(decode(&ext8(7, &[0x92, 1, 2])).unwrap(), json!([1, 2]));
    }

    #[test]
    fn numpy_ext_6_keeps_raw_data() {
        // ("<i2", (2,), "C", b"\x01\x00\x02\x00")
        let mut p = vec![0x94];
        p.extend(fixstr("<i2"));
        p.extend([0x91, 0x02]);
        p.extend(fixstr("C"));
        p.extend([0xc4, 4, 1, 0, 2, 0]);
        let v = decode(&ext8(6, &p)).unwrap();
        assert_eq!(v["$ndarray"]["dtype"], "<i2");
        assert_eq!(v["$ndarray"]["shape"], json!([2]));
        assert_eq!(v["$ndarray"]["data"], json!({"$bytes": "AQACAA=="}));
    }

    #[test]
    fn constructor_ext_uuid_and_generic_fallback() {
        let mut p = vec![0x93];
        p.extend(fixstr("uuid"));
        p.extend(fixstr("UUID"));
        p.push(0xd9);
        p.push(32);
        p.extend(b"12345678123456781234567812345678");
        assert_eq!(decode(&ext8(0, &p)).unwrap(), json!("12345678-1234-5678-1234-567812345678"));
        // unknown class: constructor argument
        let mut q = vec![0x93];
        q.extend(fixstr("my.mod"));
        q.extend(fixstr("Thing"));
        q.push(0x07);
        assert_eq!(decode(&ext8(0, &q)).unwrap(), json!(7));
    }

    #[test]
    fn tags() {
        assert_eq!(loads_typed("null", b"").unwrap(), Value::Null);
        assert_eq!(loads_typed("empty", b"").unwrap(), Value::Null);
        assert_eq!(loads_typed("bytes", b"ab").unwrap(), json!({"$bytes": "YWI="}));
        assert_eq!(loads_typed("bytearray", b"ab").unwrap(), json!({"$bytes": "YWI="}));
        assert_eq!(loads_typed("json", br#"{"a":[1,2]}"#).unwrap(), json!({"a": [1, 2]}));
        assert_eq!(loads_typed("msgpack", &[0x2a]).unwrap(), json!(42));
        let e = loads_typed("pickle", b"\x80\x04").unwrap_err().to_string();
        assert!(e.contains("pickle") && e.contains("unsupported"), "{e}");
        assert!(loads_typed("wat", b"").unwrap_err().to_string().contains("'wat'"));
        assert!(loads_typed("json", b"{").is_err());
    }

    #[test]
    fn legacy_json_lc_messages_are_revived() {
        let blob = br#"{"messages":[{"lc":2,"type":"constructor","id":["langchain","schema","messages","AIMessage"],"kwargs":{"content":"yo","id":"a","tool_calls":[{"name":"f","args":{"x":1},"id":"c1"}]}}]}"#;
        let v = loads_typed("json", blob).unwrap();
        assert_eq!(v["messages"][0]["role"], "assistant");
        assert_eq!(v["messages"][0]["content"], "yo");
        assert_eq!(v["messages"][0]["tool_calls"][0], json!({"id": "c1", "name": "f", "arguments": {"x": 1}}));
    }

    #[test]
    fn message_content_blocks_and_roles() {
        let d = json!({"content": [{"type": "text", "text": "a"}, "b", {"type": "image_url", "image_url": "x"}], "id": "1", "additional_kwargs": {}, "name": null})
            .as_object()
            .cloned()
            .unwrap();
        let v = message_value("HumanMessageChunk", &d);
        assert_eq!(v["role"], "user");
        assert_eq!(v["content"], "ab");
        assert_eq!(v["content_blocks"].as_array().unwrap().len(), 3);
        assert!(v.get("name").is_none() && v.get("additional_kwargs").is_none());
        let chat = json!({"content": "x", "role": "Critic"}).as_object().cloned().unwrap();
        assert_eq!(message_value("ChatMessage", &chat)["role"], "critic");
    }
}
