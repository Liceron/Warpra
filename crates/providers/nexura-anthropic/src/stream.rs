//! Streaming: Anthropic SSE events -> [`StreamDelta`].
//!
//! Event flow (<https://docs.anthropic.com/en/api/messages-streaming>): `message_start`, then per
//! content block `content_block_start` / `content_block_delta`* / `content_block_stop`, then
//! `message_delta` (stop reason + cumulative usage) and `message_stop`. `ping` events may appear
//! anywhere and `error` events can arrive after the 200.

use std::collections::HashMap;

use nexura_core::error::{NexuraError, Result};
use nexura_core::model::StreamDelta;
use serde_json::{Map, Value};

use crate::error::{from_stream_error, PROVIDER};
use crate::response::{map_stop_reason, usage_from_value};
use crate::request::THINKING_KEY;

/// State machine turning decoded SSE events into deltas.
#[derive(Debug, Default)]
pub(crate) struct StreamState {
    /// Content-block index -> dense tool-call index.
    tool_index: HashMap<u64, usize>,
    next_tool: usize,
    /// Thinking / redacted_thinking blocks currently streaming, by content-block index.
    open_thinking: HashMap<u64, Value>,
    /// Completed thinking blocks (re-emitted cumulatively as provider data).
    thinking_done: Vec<Value>,
    usage_counts: Map<String, Value>,
    stop_reason: Option<String>,
    message_id: Option<String>,
    model: Option<String>,
    saw_message_delta: bool,
    finished: bool,
    api_key: Option<String>,
}

fn merge_counts(into: &mut Map<String, Value>, from: &Value) {
    if let Some(obj) = from.as_object() {
        for (k, v) in obj {
            if !v.is_null() {
                into.insert(k.clone(), v.clone());
            }
        }
    }
}

impl StreamState {
    pub(crate) fn new(api_key: Option<String>) -> Self {
        Self { api_key, ..Self::default() }
    }

    /// True once `message_stop` was seen (the stream is complete).
    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    fn finish_delta(&mut self) -> StreamDelta {
        self.finished = true;
        StreamDelta::Finish {
            reason: Some(map_stop_reason(self.stop_reason.as_deref())),
            response_id: self.message_id.clone(),
            response_model: self.model.clone(),
        }
    }

    /// Handle one decoded event. `sse_event` is the `event:` line, used when the payload has no
    /// `type` field.
    pub(crate) fn handle(&mut self, sse_event: Option<&str>, data: &Value) -> Result<Vec<StreamDelta>> {
        let event_type = data.get("type").and_then(Value::as_str).or(sse_event).unwrap_or("");
        let index = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        let mut out = Vec::new();
        match event_type {
            "error" => return Err(from_stream_error(data, self.api_key.as_deref())),
            "message_start" => {
                let msg = data.get("message").unwrap_or(&Value::Null);
                self.message_id = msg.get("id").and_then(Value::as_str).map(String::from);
                self.model = msg.get("model").and_then(Value::as_str).map(String::from);
                if let Some(u) = msg.get("usage") {
                    merge_counts(&mut self.usage_counts, u);
                }
            }
            "content_block_start" => {
                let block = data.get("content_block").unwrap_or(&Value::Null);
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") => {
                        let dense = self.next_tool;
                        self.next_tool += 1;
                        self.tool_index.insert(index, dense);
                        out.push(StreamDelta::ToolCallDelta {
                            index: dense,
                            id: block.get("id").and_then(Value::as_str).map(String::from),
                            name: block.get("name").and_then(Value::as_str).map(String::from),
                            arguments_delta: None,
                        });
                    }
                    Some("thinking") => {
                        let mut b = block.clone();
                        if let Some(o) = b.as_object_mut() {
                            o.entry("thinking").or_insert_with(|| Value::String(String::new()));
                        }
                        if let Some(t) = b.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                            out.push(StreamDelta::ThinkingDelta { text: t.to_string(), signature: None });
                        }
                        self.open_thinking.insert(index, b);
                    }
                    Some("redacted_thinking") => {
                        self.open_thinking.insert(index, block.clone());
                    }
                    Some("text") => {
                        if let Some(t) = block.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                            out.push(StreamDelta::TextDelta { text: t.to_string() });
                        }
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let delta = data.get("delta").unwrap_or(&Value::Null);
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        let t = delta.get("text").and_then(Value::as_str).unwrap_or("");
                        if !t.is_empty() {
                            out.push(StreamDelta::TextDelta { text: t.to_string() });
                        }
                    }
                    Some("thinking_delta") => {
                        let t = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                        if let Some(b) = self.open_thinking.get_mut(&index) {
                            let cur = b.get("thinking").and_then(Value::as_str).unwrap_or("").to_string();
                            b["thinking"] = Value::String(cur + t);
                            if !t.is_empty() {
                                out.push(StreamDelta::ThinkingDelta { text: t.to_string(), signature: None });
                            }
                        }
                    }
                    Some("signature_delta") => {
                        let s = delta.get("signature").and_then(Value::as_str).unwrap_or("");
                        if let Some(b) = self.open_thinking.get_mut(&index) {
                            let cur = b.get("signature").and_then(Value::as_str).unwrap_or("").to_string();
                            b["signature"] = Value::String(cur + s);
                            out.push(StreamDelta::ThinkingDelta { text: String::new(), signature: Some(s.to_string()) });
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(&dense) = self.tool_index.get(&index) {
                            out.push(StreamDelta::ToolCallDelta {
                                index: dense,
                                id: None,
                                name: None,
                                arguments_delta: Some(delta.get("partial_json").and_then(Value::as_str).unwrap_or("").to_string()),
                            });
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(block) = self.open_thinking.remove(&index) {
                    self.thinking_done.push(block);
                    out.push(StreamDelta::ProviderData {
                        key: THINKING_KEY.to_string(),
                        value: Value::Array(self.thinking_done.clone()),
                    });
                }
            }
            "message_delta" => {
                self.saw_message_delta = true;
                if let Some(sr) = data.get("delta").and_then(|d| d.get("stop_reason")).and_then(Value::as_str) {
                    self.stop_reason = Some(sr.to_string());
                }
                // message_delta usage is cumulative; later values replace earlier ones.
                if let Some(u) = data.get("usage") {
                    merge_counts(&mut self.usage_counts, u);
                }
                if let Some(usage) = usage_from_value(&Value::Object(self.usage_counts.clone())) {
                    out.push(StreamDelta::Usage { usage });
                }
            }
            "message_stop" => out.push(self.finish_delta()),
            _ => {} // ping and unknown event types are ignored
        }
        Ok(out)
    }

    /// Called when the byte stream ends. Emits `Finish` if only `message_stop` was lost;
    /// a stream with no `message_delta` at all is truncated.
    pub(crate) fn finish_at_eof(&mut self) -> Result<Vec<StreamDelta>> {
        if self.finished {
            return Ok(Vec::new());
        }
        if self.saw_message_delta {
            return Ok(vec![self.finish_delta()]);
        }
        Err(NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: "stream ended before message_delta/message_stop (truncated stream)".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(events: &[Value]) -> Vec<StreamDelta> {
        let mut st = StreamState::new(None);
        let mut out = Vec::new();
        for e in events {
            out.extend(st.handle(None, e).unwrap());
        }
        out.extend(st.finish_at_eof().unwrap());
        out
    }

    #[test]
    fn tool_index_is_dense() {
        let out = run(&[
            json!({"type":"message_start","message":{"id":"m","model":"x","usage":{"input_tokens":3}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"t1","name":"a","input":{}}}),
            json!({"type":"content_block_start","index":5,"content_block":{"type":"tool_use","id":"t2","name":"b","input":{}}}),
            json!({"type":"content_block_delta","index":5,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}),
            json!({"type":"message_stop"}),
        ]);
        let idxs: Vec<usize> = out
            .iter()
            .filter_map(|d| if let StreamDelta::ToolCallDelta { index, .. } = d { Some(*index) } else { None })
            .collect();
        assert_eq!(idxs, vec![0, 1, 1]);
    }

    #[test]
    fn truncated_stream_errors() {
        let mut st = StreamState::new(None);
        st.handle(None, &json!({"type":"message_start","message":{}})).unwrap();
        assert!(st.finish_at_eof().is_err());
    }

    #[test]
    fn missing_message_stop_is_tolerated() {
        let out = run(&[json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}})]);
        assert!(matches!(out.last(), Some(StreamDelta::Finish { reason: Some(r), .. }) if r == "stop"));
    }

    #[test]
    fn event_name_used_when_type_missing() {
        let mut st = StreamState::new(None);
        let out = st.handle(Some("message_stop"), &json!({})).unwrap();
        assert!(matches!(out[0], StreamDelta::Finish { .. }));
    }

    #[test]
    fn error_event_maps() {
        let mut st = StreamState::new(None);
        let e = st.handle(None, &json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})).unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { status: 529, .. }));
    }
}
