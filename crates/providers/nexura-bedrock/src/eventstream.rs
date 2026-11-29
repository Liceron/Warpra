//! AWS event-stream binary framing decoder (used by `ConverseStream`).
//!
//! Message layout, all integers big-endian: `total_length: u32`, `headers_length: u32`,
//! `prelude_crc: u32` (CRC32 of the first 8 bytes), headers, payload, `message_crc: u32`
//! (CRC32 of everything before it). Each header is `name_len: u8`, name, `value_type: u8`, value
//! (types 0/1 bool, 2 byte, 3 short, 4 int, 5 long, 6 bytes, 7 string, 8 timestamp, 9 UUID).
//! Reference: <https://docs.aws.amazon.com/transcribe/latest/dg/event-stream.html>.

use std::collections::BTreeMap;

use nexura_core::error::{NexuraError, Result};

use crate::error::PROVIDER;

/// CRC-32 (IEEE 802.3, reflected polynomial `0xEDB88320`), as used by zlib and event streams.
pub fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *slot = c;
        }
        t
    });
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// A decoded header value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderValue {
    /// Boolean (types 0 and 1).
    Bool(bool),
    /// Integer (types 2-5) and timestamps (type 8, milliseconds).
    Int(i64),
    /// Byte array (type 6) or UUID (type 9).
    Bytes(Vec<u8>),
    /// UTF-8 string (type 7).
    Str(String),
}

/// One decoded event-stream message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventMessage {
    /// Headers by name.
    pub headers: BTreeMap<String, HeaderValue>,
    /// Raw payload bytes (JSON for Bedrock).
    pub payload: Vec<u8>,
}

impl EventMessage {
    fn str_header(&self, name: &str) -> Option<&str> {
        match self.headers.get(name) {
            Some(HeaderValue::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// `:message-type` (`event`, `exception` or `error`).
    pub fn message_type(&self) -> Option<&str> {
        self.str_header(":message-type")
    }

    /// `:event-type` (e.g. `contentBlockDelta`).
    pub fn event_type(&self) -> Option<&str> {
        self.str_header(":event-type")
    }

    /// `:exception-type` (e.g. `throttlingException`).
    pub fn exception_type(&self) -> Option<&str> {
        self.str_header(":exception-type")
    }

    /// `:error-code` of `error` messages.
    pub fn error_code(&self) -> Option<&str> {
        self.str_header(":error-code")
    }
}

fn corrupt(msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: PROVIDER.into(), message: format!("corrupt event stream: {}", msg.into()) }
}

fn parse_headers(mut b: &[u8]) -> Result<BTreeMap<String, HeaderValue>> {
    let mut out = BTreeMap::new();
    let take = |b: &mut &[u8], n: usize| -> Result<Vec<u8>> {
        if b.len() < n {
            return Err(corrupt("truncated header"));
        }
        let (h, rest) = b.split_at(n);
        *b = rest;
        Ok(h.to_vec())
    };
    while !b.is_empty() {
        let nlen = take(&mut b, 1)?[0] as usize;
        let name = String::from_utf8(take(&mut b, nlen)?).map_err(|_| corrupt("header name is not UTF-8"))?;
        let ty = take(&mut b, 1)?[0];
        let be = |v: &[u8]| v.iter().fold(0i64, |a, &x| (a << 8) | x as i64);
        let value = match ty {
            0 => HeaderValue::Bool(true),
            1 => HeaderValue::Bool(false),
            2 => HeaderValue::Int(take(&mut b, 1)?[0] as i8 as i64),
            3 => HeaderValue::Int(i16::from_be_bytes(take(&mut b, 2)?.try_into().expect("2 bytes")) as i64),
            4 => HeaderValue::Int(i32::from_be_bytes(take(&mut b, 4)?.try_into().expect("4 bytes")) as i64),
            5 | 8 => HeaderValue::Int(be(&take(&mut b, 8)?)),
            6 | 7 => {
                let l = u16::from_be_bytes(take(&mut b, 2)?.try_into().expect("2 bytes")) as usize;
                let bytes = take(&mut b, l)?;
                if ty == 7 {
                    HeaderValue::Str(String::from_utf8(bytes).map_err(|_| corrupt("header value is not UTF-8"))?)
                } else {
                    HeaderValue::Bytes(bytes)
                }
            }
            9 => HeaderValue::Bytes(take(&mut b, 16)?),
            other => return Err(corrupt(format!("unknown header value type {other}"))),
        };
        out.insert(name, value);
    }
    Ok(out)
}

/// Incremental decoder: feed arbitrary byte chunks, get complete messages (CRC-validated).
#[derive(Debug, Default)]
pub struct EventStreamDecoder {
    buf: Vec<u8>,
}

impl EventStreamDecoder {
    /// New empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes buffered but not yet forming a complete message.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    /// Append `chunk` and return every message completed by it.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<EventMessage>> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        loop {
            if self.buf.len() < 12 {
                break;
            }
            let u32_at = |o: usize| u32::from_be_bytes(self.buf[o..o + 4].try_into().expect("4 bytes"));
            let total = u32_at(0) as usize;
            let hlen = u32_at(4) as usize;
            if crc32(&self.buf[..8]) != u32_at(8) {
                return Err(corrupt("prelude CRC mismatch"));
            }
            if total < 16 || hlen > total - 16 {
                return Err(corrupt(format!("invalid lengths (total {total}, headers {hlen})")));
            }
            if self.buf.len() < total {
                break;
            }
            if crc32(&self.buf[..total - 4]) != u32_at(total - 4) {
                return Err(corrupt("message CRC mismatch"));
            }
            let headers = parse_headers(&self.buf[12..12 + hlen])?;
            let payload = self.buf[12 + hlen..total - 4].to_vec();
            self.buf.drain(..total);
            out.push(EventMessage { headers, payload });
        }
        Ok(out)
    }
}

/// Encode a message (string headers only). Used by tests and mock streams.
pub fn encode_message(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut h = Vec::new();
    for (k, v) in headers {
        h.push(k.len() as u8);
        h.extend_from_slice(k.as_bytes());
        h.push(7);
        h.extend_from_slice(&(v.len() as u16).to_be_bytes());
        h.extend_from_slice(v.as_bytes());
    }
    let total = 12 + h.len() + payload.len() + 4;
    let mut m = Vec::with_capacity(total);
    m.extend_from_slice(&(total as u32).to_be_bytes());
    m.extend_from_slice(&(h.len() as u32).to_be_bytes());
    let prelude_crc = crc32(&m);
    m.extend_from_slice(&prelude_crc.to_be_bytes());
    m.extend_from_slice(&h);
    m.extend_from_slice(payload);
    let crc = crc32(&m);
    m.extend_from_slice(&crc.to_be_bytes());
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_values() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"The quick brown fox jumps over the lazy dog"), 0x414F_A339);
    }

    #[test]
    fn roundtrip_and_split_chunks() {
        let m1 = encode_message(&[(":message-type", "event"), (":event-type", "messageStart")], br#"{"role":"assistant"}"#);
        let m2 = encode_message(&[(":message-type", "exception"), (":exception-type", "throttlingException")], br#"{"message":"slow"}"#);
        let all: Vec<u8> = m1.iter().chain(m2.iter()).copied().collect();
        let mut d = EventStreamDecoder::new();
        let mut got = Vec::new();
        for chunk in all.chunks(7) {
            got.extend(d.feed(chunk).unwrap());
        }
        assert_eq!(d.pending(), 0);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].message_type(), Some("event"));
        assert_eq!(got[0].event_type(), Some("messageStart"));
        assert_eq!(got[0].payload, br#"{"role":"assistant"}"#);
        assert_eq!(got[1].exception_type(), Some("throttlingException"));
    }

    #[test]
    fn message_with_empty_payload_and_headers() {
        let m = encode_message(&[], b"");
        assert_eq!(m.len(), 16);
        let got = EventStreamDecoder::new().feed(&m).unwrap();
        assert_eq!(got.len(), 1);
        assert!(got[0].headers.is_empty() && got[0].payload.is_empty());
    }

    #[test]
    fn detects_corruption() {
        let m = encode_message(&[(":event-type", "x")], b"{}");
        let mut bad_prelude = m.clone();
        bad_prelude[1] ^= 0xFF;
        assert!(EventStreamDecoder::new().feed(&bad_prelude).is_err());
        let mut bad_payload = m.clone();
        let n = bad_payload.len();
        bad_payload[n - 6] ^= 0x01;
        assert!(EventStreamDecoder::new().feed(&bad_payload).is_err());
        // Incomplete data is buffered, not an error.
        let mut d = EventStreamDecoder::new();
        assert!(d.feed(&m[..m.len() - 3]).unwrap().is_empty());
        assert_eq!(d.feed(&m[m.len() - 3..]).unwrap().len(), 1);
    }

    #[test]
    fn all_header_types_parse() {
        // Hand-built headers: bool true/false, byte, short, int, long, bytes, string, timestamp, uuid.
        let mut h: Vec<u8> = Vec::new();
        let mut add = |name: &str, ty: u8, val: &[u8]| {
            h.push(name.len() as u8);
            h.extend_from_slice(name.as_bytes());
            h.push(ty);
            h.extend_from_slice(val);
        };
        add("t", 0, &[]);
        add("f", 1, &[]);
        add("b", 2, &[0xFF]);
        add("s", 3, &[0xFF, 0xFE]);
        add("i", 4, &[0, 0, 1, 0]);
        add("l", 5, &[0, 0, 0, 0, 0, 0, 1, 0]);
        add("by", 6, &[0, 2, 9, 8]);
        add("st", 7, &[0, 2, b'h', b'i']);
        add("ts", 8, &[0, 0, 0, 0, 0, 0, 0, 5]);
        add("u", 9, &[7; 16]);
        let total = 12 + h.len() + 4;
        let mut m = Vec::new();
        m.extend_from_slice(&(total as u32).to_be_bytes());
        m.extend_from_slice(&(h.len() as u32).to_be_bytes());
        let pc = crc32(&m);
        m.extend_from_slice(&pc.to_be_bytes());
        m.extend_from_slice(&h);
        let c = crc32(&m);
        m.extend_from_slice(&c.to_be_bytes());
        let msg = EventStreamDecoder::new().feed(&m).unwrap().remove(0);
        assert_eq!(msg.headers["t"], HeaderValue::Bool(true));
        assert_eq!(msg.headers["f"], HeaderValue::Bool(false));
        assert_eq!(msg.headers["b"], HeaderValue::Int(-1));
        assert_eq!(msg.headers["s"], HeaderValue::Int(-2));
        assert_eq!(msg.headers["i"], HeaderValue::Int(256));
        assert_eq!(msg.headers["l"], HeaderValue::Int(256));
        assert_eq!(msg.headers["by"], HeaderValue::Bytes(vec![9, 8]));
        assert_eq!(msg.headers["st"], HeaderValue::Str("hi".into()));
        assert_eq!(msg.headers["ts"], HeaderValue::Int(5));
        assert_eq!(msg.headers["u"], HeaderValue::Bytes(vec![7; 16]));
    }
}
