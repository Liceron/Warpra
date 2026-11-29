//! Request mapping: Nexura [`GenerationRequest`] -> Anthropic Messages API body.
//!
//! Reference: <https://docs.anthropic.com/en/api/messages>

use std::collections::{BTreeSet, HashSet};

use base64::Engine;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::{Attachment, AttachmentSource, Message, Role};
use nexura_core::model::{CachePolicy, GenerationRequest, ProviderCapabilities, ToolChoice};
use serde_json::{json, Map, Value};

use crate::config::{AnthropicConfig, StructuredOutputMode};
use crate::error::PROVIDER;
use crate::models::{rejects_forced_tool, supports_effort, supports_output_format, supports_sampling};

/// Key under which thinking blocks travel in `Message::provider_data`
/// (`{"anthropic_thinking": [ {type: "thinking", thinking, signature} | {type: "redacted_thinking", data}, ... ]}`).
pub const THINKING_KEY: &str = "anthropic_thinking";

/// Default tool name for the forced structured-output tool when the request has no `schema_name`.
pub const DEFAULT_STRUCTURED_TOOL: &str = "structured_output";

/// Beta header needed when a message references a Files API `file_id`.
pub const FILES_API_BETA: &str = "files-api-2025-04-14";

pub(crate) const WRAPPED_KEY: &str = "value";
const CACHE_MARK: &str = "__nexura_cache_breakpoint";
const MAX_BREAKPOINTS: usize = 4;

/// How a structured-output request is carried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SchemaMode {
    Native,
    Tool,
}

/// Resolved structured-output plan for one request.
#[derive(Debug, Clone)]
pub(crate) struct SchemaPlan {
    pub mode: SchemaMode,
    pub tool_name: String,
    /// Non-object schemas are wrapped as `{"value": X}` on the wire.
    pub wrapped: bool,
}

/// A fully mapped request.
#[derive(Debug)]
pub(crate) struct BuiltRequest {
    pub body: Value,
    /// Betas required by the content (merged with configured betas by the caller).
    pub required_betas: Vec<String>,
    pub plan: Option<SchemaPlan>,
}

fn is_wrapped(schema: &Value) -> bool {
    schema.get("type").and_then(Value::as_str) != Some("object")
}

fn sanitize_tool_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .take(64)
        .collect();
    if cleaned.is_empty() { DEFAULT_STRUCTURED_TOOL.to_string() } else { cleaned }
}

/// Object schema for the wire: non-object answers go under `"value"`.
fn wrapped_input_schema(schema: &Value) -> Value {
    if !is_wrapped(schema) {
        return schema.clone();
    }
    let mut inner = Map::new();
    let mut defs = Vec::new();
    if let Some(obj) = schema.as_object() {
        for (k, v) in obj {
            if k == "$defs" || k == "definitions" {
                defs.push((k.clone(), v.clone()));
            } else {
                inner.insert(k.clone(), v.clone());
            }
        }
    }
    let mut out = json!({
        "type": "object",
        "properties": { WRAPPED_KEY: Value::Object(inner) },
        "required": [WRAPPED_KEY],
    });
    for (k, v) in defs {
        out[&k] = v;
    }
    out
}

/// True unless JSON outputs cannot express the schema (maps / free-form objects).
fn native_schema_ok(schema: &Value) -> bool {
    match schema {
        Value::Array(items) => items.iter().all(native_schema_ok),
        Value::Object(obj) => {
            let declared = obj.get("type");
            let is_object = match declared {
                Some(Value::String(s)) => s == "object",
                Some(Value::Array(a)) => a.iter().any(|v| v == "object"),
                _ => false,
            };
            let extra_ok = matches!(obj.get("additionalProperties"), None | Some(Value::Bool(false)));
            if !extra_ok && (is_object || obj.contains_key("properties")) {
                return false;
            }
            let has_props = obj.get("properties").is_some_and(|p| p.as_object().is_some_and(|m| !m.is_empty()));
            if is_object && !has_props {
                return false;
            }
            obj.iter()
                .filter(|(k, _)| !matches!(k.as_str(), "enum" | "const" | "default" | "examples"))
                .all(|(_, v)| native_schema_ok(v))
        }
        _ => true,
    }
}

const UNSUPPORTED_OUTPUT_KEYWORDS: [&str; 11] = [
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
];

/// A schema Anthropic JSON outputs accept: objects get `additionalProperties: false` and
/// unsupported constraint keywords are removed (`minItems` other than 0/1 too).
pub(crate) fn to_output_schema(schema: &Value) -> Value {
    fn convert(node: &Value) -> Value {
        match node {
            Value::Array(a) => Value::Array(a.iter().map(convert).collect()),
            Value::Object(obj) => {
                let mut out = Map::new();
                for (k, v) in obj {
                    if UNSUPPORTED_OUTPUT_KEYWORDS.contains(&k.as_str()) {
                        continue;
                    }
                    if k == "minItems" && !matches!(v.as_u64(), Some(0 | 1)) {
                        continue;
                    }
                    match k.as_str() {
                        "properties" | "$defs" | "definitions" if v.is_object() => {
                            let m: Map<String, Value> =
                                v.as_object().into_iter().flatten().map(|(n, s)| (n.clone(), convert(s))).collect();
                            out.insert(k.clone(), Value::Object(m));
                        }
                        "items" | "anyOf" | "allOf" | "oneOf" | "prefixItems" => {
                            out.insert(k.clone(), convert(v));
                        }
                        "additionalProperties" if v != &Value::Bool(false) => {}
                        _ => {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                }
                let is_object = match out.get("type") {
                    Some(Value::String(s)) => s == "object",
                    Some(Value::Array(a)) => a.iter().any(|v| v == "object"),
                    _ => false,
                };
                if is_object || out.contains_key("properties") {
                    out.insert("additionalProperties".into(), Value::Bool(false));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }
    convert(schema)
}

pub(crate) fn resolve_schema_plan(cfg: &AnthropicConfig, req: &GenerationRequest) -> Result<Option<SchemaPlan>> {
    let Some(schema) = &req.schema else { return Ok(None) };
    let mut mode = match cfg.structured_output {
        StructuredOutputMode::Auto if supports_output_format(&cfg.model) => SchemaMode::Native,
        StructuredOutputMode::Auto | StructuredOutputMode::Tool => SchemaMode::Tool,
        StructuredOutputMode::Native => SchemaMode::Native,
    };
    if mode == SchemaMode::Native && !native_schema_ok(schema) {
        if rejects_forced_tool(&cfg.model) {
            return Err(NexuraError::Capability {
                provider: PROVIDER.into(),
                capability: "structured_output_schema (JSON outputs cannot express maps or free-form objects, and this model rejects forced tools; give every object fixed properties)".into(),
            });
        }
        mode = SchemaMode::Tool;
    }
    let tool_name = sanitize_tool_name(req.schema_name.as_deref().unwrap_or(DEFAULT_STRUCTURED_TOOL));
    Ok(Some(SchemaPlan { mode, tool_name, wrapped: is_wrapped(schema) }))
}

fn f32_value(x: f32) -> Value {
    // Go through the shortest decimal form so 0.7f32 serialises as 0.7, not 0.699999988079071.
    let f: f64 = format!("{x}").parse().unwrap_or(f64::from(x));
    serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number)
}

fn cache_control(ttl: Option<&str>) -> Result<Value> {
    match ttl {
        None | Some("5m") => Ok(json!({"type": "ephemeral"})),
        Some("1h") => Ok(json!({"type": "ephemeral", "ttl": "1h"})),
        Some(other) => Err(NexuraError::Validation(format!(
            "anthropic: unsupported cache ttl '{other}' (use \"5m\" or \"1h\")"
        ))),
    }
}

const IMAGE_TYPES: [&str; 4] = ["image/jpeg", "image/png", "image/gif", "image/webp"];

fn unsupported_attachment(mime: &str, why: &str) -> NexuraError {
    NexuraError::Capability { provider: PROVIDER.into(), capability: format!("attachment:{mime} ({why})") }
}

/// Map an attachment to an `image` / `document` block. Returns whether it uses the Files API.
fn attachment_block(a: &Attachment) -> Result<(Value, bool)> {
    if let AttachmentSource::Url { url } = &a.source {
        if url.starts_with("gs://") {
            return Err(unsupported_attachment(&a.mime_type, "gs:// URLs are not fetchable; use HTTPS or inline data"));
        }
    }
    let is_image = IMAGE_TYPES.contains(&a.mime_type.as_str());
    let is_pdf = a.mime_type == "application/pdf";
    let is_text = a.mime_type.starts_with("text/");
    if !(is_image || is_pdf || is_text) {
        return Err(unsupported_attachment(&a.mime_type, "supported are JPEG/PNG/GIF/WebP images, PDF and text"));
    }
    let mut uses_file = false;
    let (block_type, source) = match (&a.source, is_text) {
        (AttachmentSource::Base64 { data }, true) => {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data)
                .map_err(|e| NexuraError::Validation(format!("anthropic: invalid base64 in text attachment: {e}")))?;
            let text = String::from_utf8_lossy(&bytes).into_owned();
            ("document", json!({"type": "text", "media_type": "text/plain", "data": text}))
        }
        (AttachmentSource::Url { .. }, true) => {
            return Err(unsupported_attachment(&a.mime_type, "text documents must be inline or a file id"));
        }
        (AttachmentSource::Base64 { data }, false) => (
            if is_image { "image" } else { "document" },
            json!({"type": "base64", "media_type": a.mime_type, "data": data}),
        ),
        (AttachmentSource::Url { url }, false) => {
            (if is_image { "image" } else { "document" }, json!({"type": "url", "url": url}))
        }
        (AttachmentSource::FileId { file_id }, _) => {
            uses_file = true;
            (if is_image { "image" } else { "document" }, json!({"type": "file", "file_id": file_id}))
        }
    };
    let mut block = json!({"type": block_type, "source": source});
    if block_type == "document" {
        if let Some(name) = &a.name {
            block["title"] = Value::String(name.clone());
        } else if is_text {
            block["title"] = Value::String("file".into());
        }
    }
    Ok((block, uses_file))
}

fn is_thinking(block: &Value) -> bool {
    matches!(block.get("type").and_then(Value::as_str), Some("thinking" | "redacted_thinking"))
}

/// Append blocks as a turn, merging with the previous turn when the role repeats.
fn append_or_merge(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last["role"] == role {
            if let Some(content) = last["content"].as_array_mut() {
                content.extend(blocks);
                if role == "assistant" {
                    // Thinking blocks must stay first even after merging two assistant turns.
                    let (thinking, rest): (Vec<Value>, Vec<Value>) = std::mem::take(content).into_iter().partition(is_thinking);
                    content.extend(thinking);
                    content.extend(rest);
                }
            }
            return;
        }
    }
    messages.push(json!({"role": role, "content": blocks}));
}

/// Tag the last non-thinking block as a cache breakpoint candidate.
fn tag_last(blocks: &mut [Value]) {
    if let Some(b) = blocks.iter_mut().rev().find(|b| !is_thinking(b)) {
        if let Some(obj) = b.as_object_mut() {
            obj.insert(CACHE_MARK.into(), Value::Bool(true));
        }
    }
}

struct Converted {
    system: Option<String>,
    messages: Vec<Value>,
    uses_files: bool,
}

fn convert_messages(messages: &[Message], breakpoints: &BTreeSet<usize>) -> Result<Converted> {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<Value> = Vec::new();
    let mut seen_tool_ids: HashSet<String> = HashSet::new();
    let mut uses_files = false;

    for (idx, msg) in messages.iter().enumerate() {
        match msg.role {
            Role::System => {
                let t = msg.text().trim();
                if !t.is_empty() {
                    system_parts.push(t.to_string());
                }
            }
            Role::Tool => {
                let id = msg.tool_call_id.as_deref().map(str::trim).unwrap_or("");
                if id.is_empty() {
                    return Err(NexuraError::Validation("anthropic: tool result message is missing a tool_call_id".into()));
                }
                let mut blocks = vec![json!({
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": msg.text(),
                    "is_error": msg.is_error,
                })];
                if breakpoints.contains(&idx) {
                    tag_last(&mut blocks);
                }
                append_or_merge(&mut out, "user", blocks);
            }
            Role::User => {
                let mut blocks = Vec::new();
                // Attachments first, as Anthropic recommends for images and documents.
                for a in &msg.attachments {
                    let (b, f) = attachment_block(a)?;
                    uses_files |= f;
                    blocks.push(b);
                }
                if let Some(t) = msg.content.as_deref().filter(|t| !t.is_empty()) {
                    blocks.push(json!({"type": "text", "text": t}));
                }
                if breakpoints.contains(&idx) {
                    tag_last(&mut blocks);
                }
                append_or_merge(&mut out, "user", blocks);
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                if let Some(t) = msg.content.as_deref().filter(|t| !t.is_empty()) {
                    blocks.push(json!({"type": "text", "text": t}));
                }
                for tc in &msg.tool_calls {
                    let id = tc.id.trim();
                    if id.is_empty() {
                        return Err(NexuraError::Validation(format!("anthropic: tool call '{}' has an empty id", tc.name)));
                    }
                    if !seen_tool_ids.insert(id.to_string()) {
                        return Err(NexuraError::Validation(format!("anthropic: duplicate tool use id '{id}' in request")));
                    }
                    blocks.push(json!({"type": "tool_use", "id": id, "name": tc.name, "input": tc.arguments}));
                }
                if !blocks.is_empty() {
                    // Extended thinking: signed blocks go back verbatim, before everything else.
                    let thinking: Vec<Value> = msg
                        .provider_data
                        .as_ref()
                        .and_then(|pd| pd.get(THINKING_KEY))
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter(|b| b.is_object()).cloned().collect())
                        .unwrap_or_default();
                    if breakpoints.contains(&idx) {
                        tag_last(&mut blocks);
                    }
                    let mut all = thinking;
                    all.extend(blocks);
                    append_or_merge(&mut out, "assistant", all);
                }
            }
        }
    }
    let system = if system_parts.is_empty() { None } else { Some(system_parts.join("\n\n")) };
    Ok(Converted { system, messages: out, uses_files })
}

/// Replace breakpoint markers: keep the last `allowed` ones as `cache_control`, drop the rest.
fn resolve_markers(messages: &mut [Value], allowed: usize, cc: &Value) {
    let total: usize = messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter(|b| b.get(CACHE_MARK).is_some())
        .count();
    let mut skip = total.saturating_sub(allowed);
    for m in messages.iter_mut() {
        let Some(content) = m["content"].as_array_mut() else { continue };
        for b in content {
            let Some(obj) = b.as_object_mut() else { continue };
            if obj.remove(CACHE_MARK).is_some() {
                if skip > 0 {
                    skip -= 1;
                } else {
                    obj.insert("cache_control".into(), cc.clone());
                }
            }
        }
    }
}

fn map_tools(req: &GenerationRequest) -> Result<Vec<Value>> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(req.tools.len());
    for t in &req.tools {
        let name = t.name.trim();
        if name.is_empty() {
            return Err(NexuraError::Validation("anthropic: tool definition requires a non-empty name".into()));
        }
        if !seen.insert(name.to_string()) {
            return Err(NexuraError::Validation(format!("anthropic: duplicate tool name '{name}'")));
        }
        let mut tool = json!({"name": name, "description": t.description, "input_schema": t.parameters});
        if t.strict == Some(true) {
            tool["strict"] = Value::Bool(true);
        }
        out.push(tool);
    }
    Ok(out)
}

fn map_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Tool(name) => json!({"type": "tool", "name": name}),
    }
}

fn check_thinking(body: &Map<String, Value>, budget: u32) -> Result<()> {
    let fail = |m: String| Err(NexuraError::Validation(format!("anthropic extended thinking: {m}")));
    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
    if budget < 1024 {
        return fail(format!("thinking_budget_tokens must be at least 1024, got {budget}"));
    }
    if u64::from(budget) >= max_tokens {
        return fail(format!("thinking_budget_tokens ({budget}) must be lower than max_tokens ({max_tokens})"));
    }
    if let Some(t) = body.get("temperature").and_then(Value::as_f64) {
        if (t - 1.0).abs() > f64::EPSILON {
            return fail(format!("temperature must be unset or 1 when thinking is on, got {t}"));
        }
    }
    if let Some(p) = body.get("top_p").and_then(Value::as_f64) {
        if !(0.95..=1.0).contains(&p) {
            return fail(format!("top_p must be between 0.95 and 1 when thinking is on, got {p}"));
        }
    }
    let forced = body.get("tool_choice").and_then(|t| t.get("type")).and_then(Value::as_str);
    if matches!(forced, Some("any" | "tool")) {
        return fail("cannot force a tool call (tool_choice required or a tool name, or forced-tool structured output) while thinking is on".into());
    }
    Ok(())
}

/// Build the `/v1/messages` body for `req`.
pub(crate) fn build(cfg: &AnthropicConfig, req: &GenerationRequest, stream: bool) -> Result<BuiltRequest> {
    req.validate_for(PROVIDER, &ProviderCapabilities::full_chat())?;
    let plan = resolve_schema_plan(cfg, req)?;

    let cache: Option<&CachePolicy> = req.cache.as_ref();
    let cc = match cache {
        Some(c) => Some(cache_control(c.ttl.as_deref())?),
        None => None,
    };
    let mut bp_set = BTreeSet::new();
    if let Some(c) = cache {
        for &i in &c.breakpoints {
            if i >= req.messages.len() {
                return Err(NexuraError::Validation(format!(
                    "anthropic: cache breakpoint index {i} is out of range ({} messages)",
                    req.messages.len()
                )));
            }
            bp_set.insert(i);
        }
    }

    let mut converted = convert_messages(&req.messages, &bp_set)?;
    let mut tools = map_tools(req)?;
    let mut tool_choice: Option<Value> = None;
    let mut output_config = Map::new();

    if let (Some(plan), Some(schema)) = (&plan, &req.schema) {
        match plan.mode {
            SchemaMode::Native => {
                output_config.insert(
                    "format".into(),
                    json!({"type": "json_schema", "schema": to_output_schema(&wrapped_input_schema(schema))}),
                );
            }
            SchemaMode::Tool => {
                if !tools.is_empty() {
                    return Err(NexuraError::Capability {
                        provider: PROVIDER.into(),
                        capability: "structured_output_with_tools (forced-tool structured output cannot be combined with other tools)".into(),
                    });
                }
                tools = vec![json!({
                    "name": plan.tool_name,
                    "description": "Return the final answer. Call this tool with the answer as its input.",
                    "input_schema": wrapped_input_schema(schema),
                })];
                tool_choice = Some(json!({"type": "tool", "name": plan.tool_name}));
            }
        }
    }

    // Prompt caching: one breakpoint on the system prompt (covers tools too), or on the last
    // tool when there is no system prompt. Message breakpoints use the remaining budget of four.
    let mut used = 0;
    let cache_system = cache.is_some_and(|c| c.cache_system);
    let mut system_value: Option<Value> = None;
    if let Some(sys) = &converted.system {
        if let (true, Some(cc)) = (cache_system, &cc) {
            system_value = Some(json!([{"type": "text", "text": sys, "cache_control": cc}]));
            used += 1;
        } else {
            system_value = Some(Value::String(sys.clone()));
        }
    } else if let (true, Some(cc), Some(last)) = (cache_system, &cc, tools.last_mut()) {
        last["cache_control"] = cc.clone();
        used += 1;
    }
    if let Some(cc) = &cc {
        resolve_markers(&mut converted.messages, MAX_BREAKPOINTS - used, cc);
    }

    let mut body = Map::new();
    body.insert("model".into(), Value::String(cfg.model.clone()));
    body.insert("max_tokens".into(), json!(req.max_tokens.unwrap_or(cfg.default_max_tokens)));
    body.insert("messages".into(), Value::Array(converted.messages));
    if stream {
        body.insert("stream".into(), Value::Bool(true));
    }
    if let Some(s) = system_value {
        body.insert("system".into(), s);
    }

    if let Some(effort) = &req.reasoning_effort {
        let level = if effort == "minimal" { "low" } else { effort.as_str() };
        if supports_effort(&cfg.model) && matches!(level, "low" | "medium" | "high" | "xhigh" | "max") {
            output_config.insert("effort".into(), Value::String(level.to_string()));
        } else {
            tracing::warn!(model = %cfg.model, effort = %effort, "anthropic: reasoning_effort not supported by this model; not sent");
        }
    }
    if !output_config.is_empty() {
        body.insert("output_config".into(), Value::Object(output_config));
    }

    if !tools.is_empty() {
        if tool_choice.is_none() {
            if let Some(tc) = &req.tool_choice {
                tool_choice = Some(map_tool_choice(tc));
            } else if req.parallel_tool_calls == Some(false) {
                tool_choice = Some(json!({"type": "auto"}));
            }
        }
        if req.parallel_tool_calls == Some(false) {
            if let Some(tc) = tool_choice.as_mut() {
                if tc["type"] != "none" {
                    tc["disable_parallel_tool_use"] = Value::Bool(true);
                }
            }
        }
        body.insert("tools".into(), Value::Array(tools));
        if let Some(tc) = tool_choice {
            body.insert("tool_choice".into(), tc);
        }
    }

    if supports_sampling(&cfg.model) {
        if let Some(t) = req.temperature {
            body.insert("temperature".into(), f32_value(t));
        }
        if let Some(p) = req.top_p {
            body.insert("top_p".into(), f32_value(p));
        }
    } else if req.temperature.is_some() || req.top_p.is_some() {
        tracing::warn!(model = %cfg.model, "anthropic: model does not accept temperature/top_p; not sent");
    }
    if let Some(k) = req.top_k {
        body.insert("top_k".into(), json!(k));
    }
    if !req.stop_sequences.is_empty() {
        body.insert("stop_sequences".into(), json!(req.stop_sequences));
    }
    if let Some(budget) = req.thinking_budget_tokens.filter(|b| *b > 0) {
        check_thinking(&body, budget)?;
        body.insert("thinking".into(), json!({"type": "enabled", "budget_tokens": budget}));
    }
    if let Some(user) = req.user.as_ref().filter(|u| !u.is_empty()) {
        body.insert("metadata".into(), json!({"user_id": user}));
    }
    if let Some(extra) = &req.extra {
        let clash: Vec<&str> = extra.keys().filter(|k| body.contains_key(*k)).map(String::as_str).collect();
        if !clash.is_empty() {
            return Err(NexuraError::Validation(format!(
                "anthropic: `extra` cannot replace {}, which the provider already sets; use the dedicated setting",
                clash.join(", ")
            )));
        }
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }

    let mut required_betas = Vec::new();
    if converted.uses_files {
        required_betas.push(FILES_API_BETA.to_string());
    }
    Ok(BuiltRequest { body: Value::Object(body), required_betas, plan })
}
