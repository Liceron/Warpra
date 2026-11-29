//! Wire conversion between Nexura messages/requests and Gemini `generateContent` JSON.
//!
//! Gemini does not issue tool-call ids. Calls without an id get a stable synthetic id
//! `call_{name}_{n}` (n = ordinal of the function call within the response / stream); synthetic
//! ids are never sent back to Gemini. `functionResponse` parts are matched to calls by function
//! name and order. `thoughtSignature`s are stored in `Message.provider_data` and replayed.
//!
//! References: <https://ai.google.dev/api/generate-content>,
//! <https://ai.google.dev/gemini-api/docs/thought-signatures>.

use std::collections::HashMap;

use nexura_core::error::{NexuraError, Result};
use nexura_core::message::{AttachmentSource, Message, Role, ToolCall, Usage};
use nexura_core::model::{GenerationRequest, StreamDelta, ToolChoice};
use serde_json::{Map, Value, json};

use crate::errors::{blocked_prompt_error, is_code_like};
use crate::schema::{is_empty_object_schema, to_gemini_schema};

/// `Message.provider_data` key: `{tool call id: thoughtSignature}` for the calls of one model turn.
pub const GEMINI_SIGNATURES_KEY: &str = "gemini_thought_signatures";
/// `Message.provider_data` key: a `thoughtSignature` that arrived on a text part.
pub const GEMINI_TEXT_SIGNATURE_KEY: &str = "gemini_text_signature";
/// Google's documented dummy signature for function calls the API did not generate.
pub const SKIP_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// The id used for a functionCall that came without one.
pub fn synthetic_call_id(name: &str, index: usize) -> String {
    format!("call_{name}_{index}")
}

/// Matches `^call_.+_\d+$`.
pub fn is_synthetic_call_id(id: &str) -> bool {
    let Some(rest) = id.strip_prefix("call_") else { return false };
    match rest.rsplit_once('_') {
        Some((name, digits)) => !name.is_empty() && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

/// Gemini 3 and later reject a turn whose first function call lost its signature.
pub fn signatures_enforced(model: &str) -> bool {
    let l = model.to_lowercase();
    let Some(pos) = l.find("gemini-") else { return false };
    let digits: String = l[pos + 7..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<u32>().map(|n| n >= 3).unwrap_or(false)
}

fn attachment_part(a: &nexura_core::message::Attachment) -> Value {
    match &a.source {
        AttachmentSource::Base64 { data } => json!({"inlineData": {"mimeType": a.mime_type, "data": data}}),
        AttachmentSource::Url { url } => json!({"fileData": {"mimeType": a.mime_type, "fileUri": url}}),
        AttachmentSource::FileId { file_id } => json!({"fileData": {"mimeType": a.mime_type, "fileUri": file_id}}),
    }
}

/// `(systemInstruction, contents)` for a request.
///
/// * System messages become `systemInstruction` (text only).
/// * Tool results become `functionResponse` parts; consecutive results share one user turn.
/// * `unsigned_call_signature` is put on the first function call of a model turn that has no
///   recorded signature (only pass it for models that enforce signatures).
pub fn to_gemini_request(messages: &[Message], unsigned_call_signature: Option<&str>) -> (Option<Value>, Vec<Value>) {
    let mut system: Vec<&str> = Vec::new();
    let mut contents: Vec<Value> = Vec::new();
    let mut call_names: HashMap<&str, &str> = HashMap::new();

    for msg in messages {
        if msg.role == Role::System {
            if let Some(c) = msg.content.as_deref().filter(|c| !c.trim().is_empty()) {
                system.push(c);
            }
            continue;
        }

        if msg.role == Role::Tool {
            let text = msg.content.as_deref().unwrap_or("{}");
            let parsed = serde_json::from_str::<Value>(text).unwrap_or_else(|_| json!({"output": msg.content}));
            let response = if parsed.is_object() { parsed } else { json!({"result": parsed}) };
            let name = msg
                .name
                .as_deref()
                .or_else(|| msg.tool_call_id.as_deref().and_then(|id| call_names.get(id).copied()))
                .unwrap_or("unknown_function");
            let mut fr = json!({"name": name, "response": response});
            if let Some(id) = msg.tool_call_id.as_deref().filter(|id| !id.is_empty() && !is_synthetic_call_id(id)) {
                fr["id"] = json!(id);
            }
            let part = json!({"functionResponse": fr});
            let merge = contents.last().is_some_and(|prev| {
                prev["role"] == "user"
                    && prev["parts"].as_array().is_some_and(|p| !p.is_empty() && p.iter().all(|x| x.get("functionResponse").is_some()))
            });
            if merge {
                if let Some(arr) = contents.last_mut().and_then(|p| p["parts"].as_array_mut()) {
                    arr.push(part);
                }
            } else {
                contents.push(json!({"role": "user", "parts": [part]}));
            }
            continue;
        }

        let role = if msg.role == Role::User { "user" } else { "model" };
        let mut parts: Vec<Value> = Vec::new();
        if let Some(text) = msg.content.as_deref().filter(|t| !t.is_empty()) {
            let mut p = json!({"text": text});
            if role == "model"
                && let Some(sig) = msg.provider_data.as_ref().and_then(|d| d.get(GEMINI_TEXT_SIGNATURE_KEY)).and_then(Value::as_str)
            {
                p["thoughtSignature"] = json!(sig);
            }
            parts.push(p);
        }
        parts.extend(msg.attachments.iter().map(attachment_part));

        let own = msg.provider_data.as_ref().and_then(|d| d.get(GEMINI_SIGNATURES_KEY)).and_then(Value::as_object);
        for (pos, tc) in msg.tool_calls.iter().enumerate() {
            call_names.insert(tc.id.as_str(), tc.name.as_str());
            let mut fc = json!({"name": tc.name, "args": tc.arguments});
            if !tc.id.is_empty() && !is_synthetic_call_id(&tc.id) {
                fc["id"] = json!(tc.id);
            }
            let mut part = json!({"functionCall": fc});
            let sig = own
                .and_then(|o| o.get(&tc.id))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or(if pos == 0 && role == "model" { unsigned_call_signature } else { None });
            if let Some(sig) = sig {
                part["thoughtSignature"] = json!(sig);
            }
            parts.push(part);
        }
        if !parts.is_empty() {
            contents.push(json!({"role": role, "parts": parts}));
        }
    }

    if !system.is_empty() && contents.is_empty() {
        return (None, vec![json!({"role": "user", "parts": [{"text": system.join("\n\n")}]})]);
    }
    let si = (!system.is_empty()).then(|| json!({"parts": [{"text": system.join("\n\n")}]}));
    (si, contents)
}

/// `tools` for the request: one entry with `functionDeclarations`.
pub fn to_gemini_tools(tools: &[nexura_core::tool::ToolSpec]) -> Option<Value> {
    if tools.is_empty() {
        return None;
    }
    let decls: Vec<Value> = tools
        .iter()
        .map(|t| {
            let mut d = json!({"name": t.name, "description": t.description});
            if !is_empty_object_schema(&t.parameters) {
                d["parameters"] = to_gemini_schema(&t.parameters);
            }
            d
        })
        .collect();
    Some(json!([{"functionDeclarations": decls}]))
}

/// `toolConfig` for a [`ToolChoice`].
pub fn gemini_tool_config(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!({"functionCallingConfig": {"mode": "AUTO"}}),
        ToolChoice::Required => json!({"functionCallingConfig": {"mode": "ANY"}}),
        ToolChoice::None => json!({"functionCallingConfig": {"mode": "NONE"}}),
        ToolChoice::Tool(n) => json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [n]}}),
    }
}

/// Options that shape the request body beyond the [`GenerationRequest`] itself.
#[derive(Debug, Clone, Default)]
pub struct BodyOptions {
    /// Model name (decides whether unsigned-call signatures are needed).
    pub model: String,
    /// Dummy signature for unsigned first calls on signature-enforcing models.
    pub unsigned_call_signature: Option<String>,
    /// Ask for thought summaries (`thinkingConfig.includeThoughts`).
    pub include_thoughts: bool,
    /// Send `responseJsonSchema` (raw JSON Schema) instead of the converted `responseSchema`.
    pub use_response_json_schema: bool,
}

/// f32 as a clean JSON number (0.2 stays 0.2 rather than 0.20000000298...).
fn f32_json(x: f32) -> Value {
    format!("{x}").parse::<f64>().ok().and_then(serde_json::Number::from_f64).map(Value::Number).unwrap_or(Value::Null)
}

fn merge_into(dst: &mut Map<String, Value>, src: &Map<String, Value>) {
    for (k, v) in src {
        match (dst.get_mut(k), v) {
            (Some(Value::Object(d)), Value::Object(s)) => merge_into(d, s),
            _ => {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
}

/// Build the full request body shared by `generateContent` and `streamGenerateContent`.
pub fn build_request_body(req: &GenerationRequest, opts: &BodyOptions) -> Result<Value> {
    let unsigned = if signatures_enforced(&opts.model) { opts.unsigned_call_signature.as_deref() } else { None };
    let (system, contents) = to_gemini_request(&req.messages, unsigned);
    let mut body = Map::new();
    body.insert("contents".into(), Value::Array(contents));
    if let Some(s) = system {
        body.insert("systemInstruction".into(), s);
    }
    if let Some(tools) = to_gemini_tools(&req.tools) {
        body.insert("tools".into(), tools);
        if let Some(choice) = &req.tool_choice {
            body.insert("toolConfig".into(), gemini_tool_config(choice));
        }
    }

    let mut gc = Map::new();
    if let Some(t) = req.temperature {
        gc.insert("temperature".into(), f32_json(t));
    }
    if let Some(m) = req.max_tokens.filter(|m| *m > 0) {
        gc.insert("maxOutputTokens".into(), json!(m));
    }
    if let Some(p) = req.top_p {
        gc.insert("topP".into(), f32_json(p));
    }
    if let Some(k) = req.top_k {
        gc.insert("topK".into(), json!(k));
    }
    if !req.stop_sequences.is_empty() {
        gc.insert("stopSequences".into(), json!(req.stop_sequences));
    }
    if let Some(s) = req.seed {
        gc.insert("seed".into(), json!(s));
    }
    if let Some(p) = req.presence_penalty {
        gc.insert("presencePenalty".into(), f32_json(p));
    }
    if let Some(p) = req.frequency_penalty {
        gc.insert("frequencyPenalty".into(), f32_json(p));
    }
    if let Some(schema) = &req.schema {
        gc.insert("responseMimeType".into(), json!("application/json"));
        if opts.use_response_json_schema {
            let mut raw = schema.clone();
            if let Some(o) = raw.as_object_mut() {
                o.remove("$schema");
            }
            gc.insert("responseJsonSchema".into(), raw);
        } else {
            gc.insert("responseSchema".into(), to_gemini_schema(schema));
        }
    }
    let mut thinking = Map::new();
    if let Some(b) = req.thinking_budget_tokens {
        thinking.insert("thinkingBudget".into(), json!(b));
    } else if let Some(level) = &req.reasoning_effort {
        thinking.insert("thinkingLevel".into(), json!(level.to_lowercase()));
    }
    if opts.include_thoughts {
        thinking.insert("includeThoughts".into(), json!(true));
    }
    if !thinking.is_empty() {
        gc.insert("thinkingConfig".into(), Value::Object(thinking));
    }
    if !gc.is_empty() {
        body.insert("generationConfig".into(), Value::Object(gc));
    }

    // `extra` is merged last; `generationConfig` / `toolConfig` merge recursively so callers can
    // add fields (candidateCount, responseModalities, ...) without losing the mapped ones.
    // `safetySettings`, `cachedContent`, ... pass straight through.
    if let Some(extra) = &req.extra {
        merge_into(&mut body, extra);
    }
    Ok(Value::Object(body))
}

/// Gemini `finishReason` -> Nexura finish reason (`MAX_TOKENS` -> `length`, the safety family ->
/// `content_filter`, otherwise lower-cased).
pub fn map_finish_reason(reason: Option<&str>) -> String {
    match reason {
        None | Some("") => "stop".into(),
        Some(r) if r.eq_ignore_ascii_case("MAX_TOKENS") => "length".into(),
        Some(r) if is_content_filter_finish(r) => "content_filter".into(),
        Some(r) => r.to_lowercase(),
    }
}

/// finishReason values meaning a safety or policy filter stopped the answer.
pub fn is_content_filter_finish(reason: &str) -> bool {
    matches!(
        reason.to_uppercase().as_str(),
        "SAFETY"
            | "RECITATION"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT"
            | "IMAGE_RECITATION"
            | "LANGUAGE"
            | "ESCALATION"
            | "PUP_LIMITED_DISABLED"
    )
}

/// `usageMetadata` -> [`Usage`].
///
/// `promptTokenCount` already includes cached tokens; tool-use prompt tokens are added to the
/// prompt; thinking tokens are billed as output and added to `completion_tokens` (and reported
/// as `reasoning_tokens`).
pub fn gemini_usage(um: &Value) -> Usage {
    let n = |k: &str| um.get(k).and_then(Value::as_u64);
    let prompt = match (n("promptTokenCount"), n("toolUsePromptTokenCount")) {
        (p, Some(t)) if t > 0 => Some(p.unwrap_or(0) + t),
        (p, _) => p,
    };
    let completion = match (n("candidatesTokenCount"), n("thoughtsTokenCount")) {
        (None, None) => None,
        (c, t) => Some(c.unwrap_or(0) + t.unwrap_or(0)),
    };
    let cached = n("cachedContentTokenCount");
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: n("totalTokenCount"),
        is_complete: true,
        cached_prompt_tokens: cached,
        cache_creation_input_tokens: None,
        cache_read_input_tokens: cached,
        reasoning_tokens: n("thoughtsTokenCount"),
    }
}

/// Incremental translator from Gemini response chunks (a whole response, or SSE chunks) to
/// [`StreamDelta`]s.
#[derive(Debug)]
pub struct ChunkTranslator {
    provider: &'static str,
    calls: usize,
    saw_output: bool,
    saw_finish: bool,
    finish: Option<String>,
    response_id: Option<String>,
    model_version: Option<String>,
    signatures: Map<String, Value>,
    text_signature: Option<String>,
}

impl ChunkTranslator {
    /// New translator; `provider` labels errors (`gemini` / `vertex`).
    pub fn new(provider: &'static str) -> Self {
        Self {
            provider,
            calls: 0,
            saw_output: false,
            saw_finish: false,
            finish: None,
            response_id: None,
            model_version: None,
            signatures: Map::new(),
            text_signature: None,
        }
    }

    fn bad(&self, msg: &str) -> NexuraError {
        NexuraError::ProviderResponse { provider: self.provider.into(), message: msg.into() }
    }

    /// Translate one chunk. Errors: blocked prompt, withheld answer, malformed shapes.
    pub fn feed(&mut self, chunk: &Value) -> Result<Vec<StreamDelta>> {
        if !chunk.is_object() {
            return Err(self.bad("malformed chunk from Gemini"));
        }
        let mut out = Vec::new();
        if let Some(id) = chunk.get("responseId").and_then(Value::as_str) {
            self.response_id = Some(id.into());
        }
        if let Some(v) = chunk.get("modelVersion").and_then(Value::as_str) {
            self.model_version = Some(v.into());
        }
        let candidates = chunk.get("candidates").and_then(Value::as_array).cloned().unwrap_or_default();
        if candidates.is_empty() {
            if let Some(e) = blocked_prompt_error(self.provider, chunk) {
                return Err(e);
            }
        }
        if let Some(cand) = candidates.first() {
            if !cand.is_object() {
                return Err(self.bad("malformed candidate from Gemini"));
            }
            let parts = cand.pointer("/content/parts").and_then(Value::as_array).cloned().unwrap_or_default();
            for p in &parts {
                self.part(p, &mut out)?;
            }
            if let Some(reason) = cand.get("finishReason").and_then(Value::as_str).filter(|r| !r.is_empty()) {
                if is_content_filter_finish(reason) && !self.saw_output {
                    let safe = if is_code_like(reason) { reason } else { "SAFETY" };
                    return Err(NexuraError::ProviderContentFilter {
                        provider: self.provider.into(),
                        message: format!("Gemini withheld the answer (finishReason: {safe})"),
                    });
                }
                self.saw_finish = true;
                self.finish = Some(reason.to_string());
            }
        }
        if let Some(um) = chunk.get("usageMetadata").filter(|u| u.is_object()) {
            out.push(StreamDelta::Usage { usage: gemini_usage(um) });
        }
        Ok(out)
    }

    fn part(&mut self, p: &Value, out: &mut Vec<StreamDelta>) -> Result<()> {
        if !p.is_object() {
            return Err(self.bad("malformed part from Gemini"));
        }
        let signature = p.get("thoughtSignature").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        let is_thought = p.get("thought").and_then(Value::as_bool) == Some(true);
        if let Some(text) = p.get("text").and_then(Value::as_str) {
            if is_thought {
                out.push(StreamDelta::ThinkingDelta { text: text.to_string(), signature: signature.clone() });
            } else {
                if !text.is_empty() {
                    self.saw_output = true;
                    out.push(StreamDelta::TextDelta { text: text.to_string() });
                }
                if let Some(s) = &signature {
                    self.text_signature = Some(s.clone());
                }
            }
        }
        if let Some(fc) = p.get("functionCall").filter(|f| f.is_object()) {
            let idx = self.calls;
            self.calls += 1;
            let name = fc.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).map(str::to_string).unwrap_or_else(|| format!("tool_{idx}"));
            let id = match fc.get("id").and_then(Value::as_str) {
                Some(i) if !i.is_empty() => i.to_string(),
                _ => synthetic_call_id(&name, idx),
            };
            let args = match fc.get("args") {
                None | Some(Value::Null) => json!({}),
                Some(v @ Value::Object(_)) => v.clone(),
                Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                    Ok(v @ Value::Object(_)) => v,
                    _ => json!({"raw": s}),
                },
                Some(other) => json!({"value": other}),
            };
            if let Some(s) = signature {
                self.signatures.insert(id.clone(), json!(s));
            }
            self.saw_output = true;
            out.push(StreamDelta::ToolCallDelta {
                index: idx,
                id: Some(id),
                name: Some(name),
                arguments_delta: Some(args.to_string()),
            });
        }
        Ok(())
    }

    /// Closing deltas: provider data (signatures) then `Finish`. With `require_finish` a missing
    /// `finishReason` is a truncated-stream error; otherwise it defaults to `stop`.
    pub fn finish(self, require_finish: bool) -> Result<Vec<StreamDelta>> {
        if require_finish && !self.saw_finish {
            return Err(self.bad("Gemini stream ended without a finishReason (truncated stream)"));
        }
        let mut out = Vec::new();
        if !self.signatures.is_empty() {
            out.push(StreamDelta::ProviderData { key: GEMINI_SIGNATURES_KEY.into(), value: Value::Object(self.signatures) });
        }
        if let Some(s) = self.text_signature {
            out.push(StreamDelta::ProviderData { key: GEMINI_TEXT_SIGNATURE_KEY.into(), value: json!(s) });
        }
        out.push(StreamDelta::Finish {
            reason: Some(map_finish_reason(self.finish.as_deref())),
            response_id: self.response_id,
            response_model: self.model_version,
        });
        Ok(out)
    }
}

/// Build the assistant [`ToolCall`] list from arguments (helper for tests/consumers).
pub fn tool_call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall { id: id.into(), name: name.into(), raw_arguments: Some(args.to_string()), arguments: args }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::message::ToolResult;
    use nexura_core::tool::ToolSpec;

    #[test]
    fn synthetic_ids() {
        assert_eq!(synthetic_call_id("get_weather", 0), "call_get_weather_0");
        assert!(is_synthetic_call_id("call_get_weather_0"));
        assert!(is_synthetic_call_id("call_a_b_12"));
        assert!(!is_synthetic_call_id("call_abc"));
        assert!(!is_synthetic_call_id("abc_1"));
        assert!(!is_synthetic_call_id("call__1"));
    }

    #[test]
    fn signature_enforcement_by_model() {
        assert!(signatures_enforced("gemini-3-pro-preview"));
        assert!(signatures_enforced("gemini-3.1-pro"));
        assert!(!signatures_enforced("gemini-2.5-flash"));
        assert!(!signatures_enforced("text-embedding-004"));
    }

    #[test]
    fn system_and_roles_and_parts() {
        let msgs = vec![
            Message::system("be brief"),
            Message::user("hi").with_attachment(nexura_core::Attachment::base64("image/png", "QUJD")),
            Message::assistant("hello"),
            Message::user("see").with_attachment(nexura_core::Attachment::url("application/pdf", "gs://b/o.pdf")),
        ];
        let (si, contents) = to_gemini_request(&msgs, None);
        assert_eq!(si.unwrap(), json!({"parts": [{"text": "be brief"}]}));
        assert_eq!(
            contents,
            vec![
                json!({"role": "user", "parts": [{"text": "hi"}, {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}]}),
                json!({"role": "model", "parts": [{"text": "hello"}]}),
                json!({"role": "user", "parts": [{"text": "see"}, {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://b/o.pdf"}}]}),
            ]
        );
    }

    #[test]
    fn system_only_becomes_user_turn() {
        let (si, c) = to_gemini_request(&[Message::system("x")], None);
        assert!(si.is_none());
        assert_eq!(c, vec![json!({"role": "user", "parts": [{"text": "x"}]})]);
    }

    #[test]
    fn function_call_roundtrip_with_signatures_and_id_rules() {
        let mut assistant = Message::assistant_tool_calls(
            None,
            vec![
                tool_call("call_get_weather_0", "get_weather", json!({"city": "Paris"})),
                tool_call("gem-id-7", "get_time", json!({})),
            ],
        );
        assistant.provider_data = Some(json!({GEMINI_SIGNATURES_KEY: {"call_get_weather_0": "SIG0"}}));
        let r1 = Message::tool(&ToolResult { tool_call_id: "call_get_weather_0".into(), name: "get_weather".into(), content: "{\"temp\": 20}".into(), is_error: false });
        let r2 = Message::tool(&ToolResult { tool_call_id: "gem-id-7".into(), name: "get_time".into(), content: "12:00".into(), is_error: false });
        let (_, c) = to_gemini_request(&[Message::user("weather?"), assistant, r1, r2], None);
        assert_eq!(c.len(), 3);
        assert_eq!(
            c[1],
            json!({"role": "model", "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "SIG0"},
                {"functionCall": {"name": "get_time", "args": {}, "id": "gem-id-7"}}
            ]})
        );
        // consecutive results merged in order; synthetic id omitted, Gemini id echoed;
        // non-JSON becomes {"output": ..}.
        assert_eq!(
            c[2],
            json!({"role": "user", "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"temp": 20}}},
                {"functionResponse": {"name": "get_time", "response": {"output": "12:00"}, "id": "gem-id-7"}}
            ]})
        );
    }

    #[test]
    fn tool_message_name_recovered_from_call_and_scalar_results_wrapped() {
        let assistant = Message::assistant_tool_calls(None, vec![tool_call("call_f_0", "f", json!({}))]);
        let mut tool = Message::tool(&ToolResult { tool_call_id: "call_f_0".into(), name: String::new(), content: "[1,2]".into(), is_error: false });
        tool.name = None;
        let (_, c) = to_gemini_request(&[Message::user("x"), assistant, tool], None);
        assert_eq!(c[2]["parts"][0], json!({"functionResponse": {"name": "f", "response": {"result": [1, 2]}}}));
    }

    #[test]
    fn unsigned_first_call_gets_skip_signature() {
        let a = Message::assistant_tool_calls(None, vec![tool_call("call_a_0", "a", json!({})), tool_call("call_b_1", "b", json!({}))]);
        let (_, c) = to_gemini_request(&[Message::user("x"), a], Some(SKIP_SIGNATURE_VALIDATOR));
        assert_eq!(c[1]["parts"][0]["thoughtSignature"], SKIP_SIGNATURE_VALIDATOR);
        assert!(c[1]["parts"][1].get("thoughtSignature").is_none());
    }

    #[test]
    fn text_signature_replayed() {
        let mut a = Message::assistant("answer");
        a.provider_data = Some(json!({GEMINI_TEXT_SIGNATURE_KEY: "TSIG"}));
        let (_, c) = to_gemini_request(&[Message::user("q"), a], None);
        assert_eq!(c[1]["parts"][0], json!({"text": "answer", "thoughtSignature": "TSIG"}));
    }

    #[test]
    fn tools_and_tool_config() {
        let tools = vec![
            ToolSpec::new("a", "does a", json!({"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": false, "required": ["x"]})),
            ToolSpec::new("noargs", "none", json!({"type": "object", "properties": {}})),
        ];
        assert_eq!(
            to_gemini_tools(&tools).unwrap(),
            json!([{"functionDeclarations": [
                {"name": "a", "description": "does a", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}},
                {"name": "noargs", "description": "none"}
            ]}])
        );
        assert!(to_gemini_tools(&[]).is_none());
        assert_eq!(gemini_tool_config(&ToolChoice::Auto), json!({"functionCallingConfig": {"mode": "AUTO"}}));
        assert_eq!(gemini_tool_config(&ToolChoice::Required), json!({"functionCallingConfig": {"mode": "ANY"}}));
        assert_eq!(gemini_tool_config(&ToolChoice::None), json!({"functionCallingConfig": {"mode": "NONE"}}));
        assert_eq!(
            gemini_tool_config(&ToolChoice::Tool("a".into())),
            json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["a"]}})
        );
    }

    #[test]
    fn full_generation_config_and_extra_merge() {
        let mut req = GenerationRequest::new(vec![Message::user("hi")]);
        req.max_tokens = Some(100);
        req.temperature = Some(0.5);
        req.top_p = Some(0.9);
        req.top_k = Some(40);
        req.seed = Some(7);
        req.presence_penalty = Some(0.1);
        req.frequency_penalty = Some(0.2);
        req.stop_sequences = vec!["END".into()];
        req.thinking_budget_tokens = Some(512);
        req.schema = Some(json!({"type": "object", "additionalProperties": false, "properties": {"a": {"type": "string"}}}));
        let mut extra = Map::new();
        extra.insert("safetySettings".into(), json!([{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]));
        extra.insert("generationConfig".into(), json!({"candidateCount": 1}));
        req.extra = Some(extra);
        let body = build_request_body(&req, &BodyOptions { model: "gemini-2.5-flash".into(), include_thoughts: true, ..Default::default() }).unwrap();
        assert_eq!(
            body["generationConfig"],
            json!({
                "temperature": 0.5, "maxOutputTokens": 100, "topP": 0.9, "topK": 40,
                "stopSequences": ["END"], "seed": 7, "presencePenalty": 0.1, "frequencyPenalty": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": {"type": "object", "properties": {"a": {"type": "string"}}},
                "thinkingConfig": {"thinkingBudget": 512, "includeThoughts": true},
                "candidateCount": 1
            })
        );
        assert_eq!(body["safetySettings"][0]["threshold"], "BLOCK_NONE");
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn response_json_schema_option_and_reasoning_effort() {
        let mut req = GenerationRequest::new(vec![Message::user("hi")]);
        req.schema = Some(json!({"$schema": "x", "type": "object", "additionalProperties": false}));
        req.reasoning_effort = Some("LOW".into());
        let body = build_request_body(&req, &BodyOptions { model: "gemini-3-pro".into(), use_response_json_schema: true, ..Default::default() }).unwrap();
        assert_eq!(body["generationConfig"]["responseJsonSchema"], json!({"type": "object", "additionalProperties": false}));
        assert!(body["generationConfig"].get("responseSchema").is_none());
        assert_eq!(body["generationConfig"]["thinkingConfig"], json!({"thinkingLevel": "low"}));
    }

    #[test]
    fn tool_config_only_with_tools() {
        let mut req = GenerationRequest::new(vec![Message::user("hi")]);
        req.tool_choice = Some(ToolChoice::Required);
        let b = build_request_body(&req, &BodyOptions::default()).unwrap();
        assert!(b.get("toolConfig").is_none());
        req.tools = vec![ToolSpec::new("t", "d", json!({"type": "object", "properties": {"q": {"type": "string"}}}))];
        let b = build_request_body(&req, &BodyOptions::default()).unwrap();
        assert_eq!(b["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
    }

    #[test]
    fn finish_reason_mapping() {
        assert_eq!(map_finish_reason(None), "stop");
        assert_eq!(map_finish_reason(Some("STOP")), "stop");
        assert_eq!(map_finish_reason(Some("MAX_TOKENS")), "length");
        assert_eq!(map_finish_reason(Some("SAFETY")), "content_filter");
        assert_eq!(map_finish_reason(Some("MALFORMED_FUNCTION_CALL")), "malformed_function_call");
    }

    #[test]
    fn usage_mapping() {
        let u = gemini_usage(&json!({"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 25, "cachedContentTokenCount": 4, "thoughtsTokenCount": 10}));
        assert_eq!(u.prompt_tokens, Some(10));
        assert_eq!(u.completion_tokens, Some(15));
        assert_eq!(u.total_tokens, Some(25));
        assert_eq!(u.cached_prompt_tokens, Some(4));
        assert_eq!(u.reasoning_tokens, Some(10));
        let none = gemini_usage(&json!({"promptTokenCount": 3}));
        assert_eq!(none.completion_tokens, None);
    }

    #[test]
    fn translator_handles_thought_text_call_and_signatures() {
        let mut t = ChunkTranslator::new("gemini");
        let d = t
            .feed(&json!({"candidates": [{"content": {"role": "model", "parts": [
                {"text": "thinking...", "thought": true},
                {"text": "Hello", "thoughtSignature": "TS"},
                {"functionCall": {"name": "f", "args": {"a": 1}}, "thoughtSignature": "CS"}
            ]}, "finishReason": "STOP"}], "responseId": "r1", "modelVersion": "m1",
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3}}))
            .unwrap();
        assert!(matches!(&d[0], StreamDelta::ThinkingDelta { text, .. } if text == "thinking..."));
        assert!(matches!(&d[1], StreamDelta::TextDelta { text } if text == "Hello"));
        assert!(matches!(&d[2], StreamDelta::ToolCallDelta { index: 0, id: Some(id), .. } if id == "call_f_0"));
        assert!(matches!(&d[3], StreamDelta::Usage { .. }));
        let f = t.finish(true).unwrap();
        assert!(matches!(&f[0], StreamDelta::ProviderData { key, value } if key == GEMINI_SIGNATURES_KEY && value["call_f_0"] == "CS"));
        assert!(matches!(&f[1], StreamDelta::ProviderData { key, value } if key == GEMINI_TEXT_SIGNATURE_KEY && value == "TS"));
        assert!(matches!(&f[2], StreamDelta::Finish { reason: Some(r), response_id: Some(i), response_model: Some(m) } if r == "stop" && i == "r1" && m == "m1"));
    }

    #[test]
    fn translator_blocked_and_withheld_and_truncated() {
        let mut t = ChunkTranslator::new("gemini");
        assert!(matches!(t.feed(&json!({"promptFeedback": {"blockReason": "SAFETY"}})), Err(NexuraError::ProviderContentFilter { .. })));
        let mut t = ChunkTranslator::new("gemini");
        assert!(matches!(
            t.feed(&json!({"candidates": [{"finishReason": "SAFETY"}]})),
            Err(NexuraError::ProviderContentFilter { .. })
        ));
        let mut t = ChunkTranslator::new("gemini");
        t.feed(&json!({"candidates": [{"content": {"parts": [{"text": "x"}]}}]})).unwrap();
        assert!(matches!(t.finish(true), Err(NexuraError::ProviderResponse { .. })));
    }

    #[test]
    fn translator_text_before_safety_finish_is_not_error() {
        let mut t = ChunkTranslator::new("gemini");
        t.feed(&json!({"candidates": [{"content": {"parts": [{"text": "partial"}]}, "finishReason": "SAFETY"}]})).unwrap();
        let f = t.finish(true).unwrap();
        assert!(matches!(f.last().unwrap(), StreamDelta::Finish { reason: Some(r), .. } if r == "content_filter"));
    }

    #[test]
    fn translator_normalizes_call_args() {
        let mut t = ChunkTranslator::new("gemini");
        let d = t
            .feed(&json!({"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "a", "args": "{\"k\":1}", "id": "gid"}},
                {"functionCall": {"name": "b"}},
                {"functionCall": {"name": "c", "args": "not json"}}
            ]}}]}))
            .unwrap();
        let args: Vec<&str> = d.iter().filter_map(|x| if let StreamDelta::ToolCallDelta { arguments_delta: Some(a), .. } = x { Some(a.as_str()) } else { None }).collect();
        assert_eq!(args, vec!["{\"k\":1}", "{}", "{\"raw\":\"not json\"}"]);
        assert!(matches!(&d[0], StreamDelta::ToolCallDelta { id: Some(id), .. } if id == "gid"));
        assert!(matches!(&d[1], StreamDelta::ToolCallDelta { id: Some(id), index: 1, .. } if id == "call_b_1"));
    }
}
