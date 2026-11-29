//! [`GeminiChat`]: [`ChatModel`] over `generateContent` / `streamGenerateContent`.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, SseEvent, sse_stream};
use nexura_core::message::ModelResponse;
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta, collect_stream};
use serde_json::Value;

use crate::config::{GeminiClient, GeminiConfig};
use crate::convert::{BodyOptions, ChunkTranslator, SKIP_SIGNATURE_VALIDATOR, build_request_body};
use crate::errors::{blocked_prompt_error, map_stream_error};

/// Coding-agent CLI aliases that are not real model ids.
const INVALID_CLI_ALIASES: &[&str] = &["gemini-cli", "cli", "gemini", "gemini-code", "antigravity-gemini"];

/// Gemini chat model for AI Studio or Vertex AI (chosen by the [`GeminiConfig`]).
///
/// * Endpoint: `POST {base}/models/{model}:generateContent`, streaming via
///   `:streamGenerateContent?alt=sse` (<https://ai.google.dev/api/generate-content>).
/// * Function calling, structured output, multimodal parts, thinking and thought signatures.
#[derive(Clone)]
pub struct GeminiChat {
    model: String,
    model_id: String,
    client: Arc<GeminiClient>,
    unsigned_call_signature: Option<String>,
    include_thoughts: bool,
    use_response_json_schema: bool,
    caps: ProviderCapabilities,
}

impl std::fmt::Debug for GeminiChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiChat").field("model_id", &self.model_id).field("config", &self.client.config).finish()
    }
}

impl GeminiChat {
    /// Create a model on the given endpoint. Rejects coding-agent CLI aliases as model ids.
    pub fn new(model: impl Into<String>, config: GeminiConfig, transport: DynTransport) -> Result<Self> {
        let model = model.into();
        if model.trim().is_empty() || INVALID_CLI_ALIASES.contains(&model.to_lowercase().as_str()) {
            return Err(NexuraError::Capability {
                provider: model,
                capability: "model_id (use a concrete model such as 'gemini-2.5-flash')".into(),
            });
        }
        let prefix = config.provider();
        Ok(Self {
            model_id: format!("{prefix}:{model}"),
            model,
            client: Arc::new(GeminiClient::new(config, transport)),
            unsigned_call_signature: Some(SKIP_SIGNATURE_VALIDATOR.into()),
            include_thoughts: false,
            use_response_json_schema: false,
            caps: ProviderCapabilities::full_chat(),
        })
    }

    /// AI Studio model using `GEMINI_API_KEY` / `GOOGLE_API_KEY`.
    pub fn from_env(model: impl Into<String>, transport: DynTransport) -> Result<Self> {
        Self::new(model, GeminiConfig::from_env()?, transport)
    }

    /// Vertex AI model using `GOOGLE_APPLICATION_CREDENTIALS` / `GOOGLE_CLOUD_PROJECT` /
    /// `GOOGLE_CLOUD_LOCATION` (see [`GeminiConfig::vertex_from_env`]).
    pub fn vertex_from_env(model: impl Into<String>, transport: DynTransport) -> Result<Self> {
        Self::new(model, GeminiConfig::vertex_from_env(transport.clone())?, transport)
    }

    /// Request thought summaries (`thinkingConfig.includeThoughts`), surfaced as thinking deltas.
    pub fn with_include_thoughts(mut self, yes: bool) -> Self {
        self.include_thoughts = yes;
        self
    }

    /// Send structured output as `responseJsonSchema` (raw JSON Schema) rather than the
    /// OpenAPI-subset `responseSchema`.
    pub fn with_response_json_schema(mut self, yes: bool) -> Self {
        self.use_response_json_schema = yes;
        self
    }

    /// Signature put on an unsigned first function call for Gemini 3+ models
    /// (`None` sends nothing). Default: Google's `skip_thought_signature_validator`.
    pub fn with_unsigned_call_signature(mut self, sig: Option<String>) -> Self {
        self.unsigned_call_signature = sig;
        self
    }

    /// Override declared capabilities.
    pub fn with_capabilities(mut self, caps: ProviderCapabilities) -> Self {
        self.caps = caps;
        self
    }

    /// The bare model name.
    pub fn model(&self) -> &str {
        &self.model
    }

    fn body(&self, request: &GenerationRequest) -> Result<Value> {
        request.validate_for(&self.model_id, &self.caps)?;
        build_request_body(
            request,
            &BodyOptions {
                model: self.model.clone(),
                unsigned_call_signature: self.unsigned_call_signature.clone(),
                include_thoughts: self.include_thoughts,
                use_response_json_schema: self.use_response_json_schema,
            },
        )
    }
}

#[async_trait]
impl ChatModel for GeminiChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.caps
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        let body = self.body(&request)?;
        let url = self.client.config.model_url(&self.model, "generateContent");
        let resp = self.client.post_json(url, &body, &request.extra_headers, request.timeout, false, ctx).await?;
        let provider = self.client.config.provider();
        let data = resp
            .json()
            .await
            .map_err(|_| NexuraError::ProviderResponse { provider: provider.into(), message: "malformed JSON response from Gemini".into() })?;
        let has_candidates = data.get("candidates").and_then(Value::as_array).is_some_and(|c| !c.is_empty());
        if !has_candidates {
            if let Some(e) = blocked_prompt_error(provider, &data) {
                return Err(e);
            }
            return Err(NexuraError::ProviderResponse { provider: provider.into(), message: "Gemini response missing valid candidates list".into() });
        }
        let mut tr = ChunkTranslator::new(provider);
        let mut deltas = tr.feed(&data)?;
        deltas.extend(tr.finish(false)?);
        let stream: BoxDeltaStream = Box::pin(futures::stream::iter(deltas.into_iter().map(Ok)));
        collect_stream(stream).await
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let body = self.body(&request)?;
        let url = format!("{}?alt=sse", self.client.config.model_url(&self.model, "streamGenerateContent"));
        let resp = self.client.post_json(url, &body, &request.extra_headers, request.timeout, true, ctx).await?;
        let provider = self.client.config.provider();
        let ectx = self.client.error_context();
        let cancel = ctx.cancel.clone();
        let mut events = sse_stream(resp.body);
        let out = async_stream::try_stream! {
            let mut tr = ChunkTranslator::new(provider);
            loop {
                let next: Option<Result<SseEvent>> = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => Some(Err(NexuraError::StreamCancelled("stream cancelled".into()))),
                    n = events.next() => n,
                };
                let Some(ev) = next else { break };
                let ev = ev?;
                let data = ev.data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break;
                }
                let chunk: Value = serde_json::from_str(data).map_err(|_| NexuraError::ProviderResponse {
                    provider: provider.into(),
                    message: "malformed SSE chunk from Gemini".into(),
                })?;
                if chunk.get("error").is_some() {
                    Err(map_stream_error(provider, &chunk, &ectx))?;
                }
                for d in tr.feed(&chunk)? {
                    yield d;
                }
            }
            for d in tr.finish(true)? {
                yield d;
            }
        };
        let boxed: futures::stream::BoxStream<'static, Result<StreamDelta>> = Box::pin(out);
        Ok(boxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{StaticTokenProvider, test_support};
    use nexura_core::http::{Method, MockResponse, MockTransport};
    use nexura_core::message::{Message, ToolResult};
    use nexura_core::model::ToolChoice;
    use nexura_core::tool::ToolSpec;
    use serde_json::json;

    const GEN_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";

    fn chat(mock: &MockTransport) -> GeminiChat {
        GeminiChat::new("gemini-2.5-flash", GeminiConfig::api_key("KEY123"), mock.clone().arc()).unwrap()
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::new()
    }

    fn weather_tool() -> ToolSpec {
        ToolSpec::new(
            "get_weather",
            "Weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}),
        )
    }

    #[tokio::test]
    async fn generate_text_request_and_response() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(
            200,
            json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi "}, {"text": "there"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10, "cachedContentTokenCount": 2},
                "modelVersion": "gemini-2.5-flash-001", "responseId": "resp-1"
            }),
        ));
        let mut req = GenerationRequest::new(vec![Message::system("sys"), Message::user("hello")]);
        req.max_tokens = Some(64);
        req.temperature = Some(0.2);
        let r = chat(&mock).generate(req, &ctx()).await.unwrap();
        assert_eq!(r.message.content.as_deref(), Some("Hi there"));
        assert_eq!(r.finish_reason.as_deref(), Some("stop"));
        assert_eq!(r.response_id.as_deref(), Some("resp-1"));
        assert_eq!(r.response_model.as_deref(), Some("gemini-2.5-flash-001"));
        let u = r.usage.unwrap();
        assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens, u.cached_prompt_tokens), (Some(7), Some(3), Some(10), Some(2)));

        let sent = mock.last_request().unwrap();
        assert_eq!(sent.url, GEN_URL);
        assert_eq!(sent.method, Method::Post);
        assert_eq!(sent.header_value("x-goog-api-key"), Some("KEY123"));
        assert_eq!(sent.header_value("content-type"), Some("application/json"));
        assert!(sent.header_value("authorization").is_none());
        assert_eq!(
            sent.json_body().unwrap(),
            json!({
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "systemInstruction": {"parts": [{"text": "sys"}]},
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 64}
            })
        );
    }

    #[tokio::test]
    async fn multi_turn_function_calling_with_id_synthesis_and_signatures() {
        let mock = MockTransport::new();
        // Turn 1: model asks for two calls, first one signed, one with a Gemini-issued id.
        mock.push(MockResponse::json(
            200,
            json!({"candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "SIG-A"},
                {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}, "id": "gid-9"}}
            ]}, "finishReason": "STOP"}]}),
        ));
        mock.push(MockResponse::json(
            200,
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Paris 20, Rome 25"}]}, "finishReason": "STOP"}]}),
        ));
        let model = chat(&mock);
        let mut req = GenerationRequest::new(vec![Message::user("weather in Paris and Rome?")]).with_tools(vec![weather_tool()]);
        req.tool_choice = Some(ToolChoice::Auto);
        let first = model.generate(req.clone(), &ctx()).await.unwrap();
        let calls = &first.message.tool_calls;
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_get_weather_0");
        assert_eq!(calls[1].id, "gid-9");
        assert_eq!(calls[0].arguments, json!({"city": "Paris"}));

        // request 1 shape
        let r1 = mock.requests()[0].json_body().unwrap();
        assert_eq!(
            r1["tools"],
            json!([{"functionDeclarations": [{"name": "get_weather", "description": "Weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}])
        );
        assert_eq!(r1["toolConfig"], json!({"functionCallingConfig": {"mode": "AUTO"}}));

        // Turn 2: feed back the assistant message verbatim (with provider_data) plus results.
        let mut msgs = req.messages.clone();
        msgs.push(first.message.clone());
        for c in &first.message.tool_calls {
            let out = if c.arguments["city"] == "Paris" { "{\"temp\": 20}" } else { "{\"temp\": 25}" };
            msgs.push(Message::tool(&ToolResult { tool_call_id: c.id.clone(), name: c.name.clone(), content: out.into(), is_error: false }));
        }
        let mut req2 = GenerationRequest::new(msgs).with_tools(vec![weather_tool()]);
        req2.tool_choice = Some(ToolChoice::Auto);
        let second = model.generate(req2, &ctx()).await.unwrap();
        assert_eq!(second.message.content.as_deref(), Some("Paris 20, Rome 25"));

        let r2 = mock.requests()[1].json_body().unwrap();
        assert_eq!(
            r2["contents"],
            json!([
                {"role": "user", "parts": [{"text": "weather in Paris and Rome?"}]},
                {"role": "model", "parts": [
                    {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "SIG-A"},
                    {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}, "id": "gid-9"}}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "get_weather", "response": {"temp": 20}}},
                    {"functionResponse": {"name": "get_weather", "response": {"temp": 25}, "id": "gid-9"}}
                ]}
            ])
        );
    }

    #[tokio::test]
    async fn thought_parts_become_provider_data_not_text() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(
            200,
            json!({"candidates": [{"content": {"parts": [
                {"text": "hmm", "thought": true},
                {"text": "42", "thoughtSignature": "TS1"}
            ]}, "finishReason": "STOP"}]}),
        ));
        let r = chat(&mock).generate(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap();
        assert_eq!(r.message.content.as_deref(), Some("42"));
        let pd = r.message.provider_data.clone().unwrap();
        assert_eq!(pd["gemini_text_signature"], "TS1");
        assert_eq!(pd["thinking"][0]["thinking"], "hmm");
        // replay carries the signature on the text part
        let mock2 = MockTransport::new();
        mock2.push(MockResponse::json(200, json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})));
        chat(&mock2).generate(GenerationRequest::new(vec![Message::user("q"), r.message, Message::user("again")]), &ctx()).await.unwrap();
        let body = mock2.last_request().unwrap().json_body().unwrap();
        assert_eq!(body["contents"][1]["parts"][0], json!({"text": "42", "thoughtSignature": "TS1"}));
    }

    #[tokio::test]
    async fn gemini3_unsigned_call_gets_skip_signature() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})));
        let m = GeminiChat::new("gemini-3-pro-preview", GeminiConfig::api_key("k"), mock.clone().arc()).unwrap();
        let a = Message::assistant_tool_calls(None, vec![crate::convert::tool_call("call_f_0", "f", json!({}))]);
        m.generate(GenerationRequest::new(vec![Message::user("x"), a]), &ctx()).await.unwrap();
        let body = mock.last_request().unwrap().json_body().unwrap();
        assert_eq!(body["contents"][1]["parts"][0]["thoughtSignature"], "skip_thought_signature_validator");
    }

    #[tokio::test]
    async fn blocked_prompt_and_safety_finish_are_content_filter() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"promptFeedback": {"blockReason": "SAFETY"}})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderContentFilter { .. }), "{e:?}");
        mock.push(MockResponse::json(200, json!({"candidates": [{"finishReason": "SAFETY"}]})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderContentFilter { .. }), "{e:?}");
        mock.push(MockResponse::json(200, json!({})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderResponse { .. }));
    }

    #[tokio::test]
    async fn http_errors_are_mapped_and_key_is_not_leaked() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(403, json!({"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "key KEY123 denied"}})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        assert!(!e.to_string().contains("KEY123"));

        mock.push(MockResponse::json(400, json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad KEY123 field"}})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderClient { status: 400, .. }));
        assert!(!e.to_string().contains("KEY123"));

        mock.push(MockResponse::json(429, json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "q"}})).with_header("retry-after", "3"));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert_eq!(e.retry_after(), Some(std::time::Duration::from_secs(3)));

        mock.push(MockResponse::json(503, json!({"error": {"code": 503, "status": "UNAVAILABLE", "message": "x"}})));
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { status: 503, .. }));
    }

    #[tokio::test]
    async fn stream_function_calls_text_usage_and_signatures() {
        let mock = MockTransport::new();
        let c1 = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Let me "}]}}], "modelVersion": "mv"});
        let c2 = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "check."}]}}]});
        let c3 = json!({"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "SSIG"}]}}]});
        let c4 = json!({"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 6, "totalTokenCount": 17}, "responseId": "rid"});
        let strs: Vec<String> = [c1, c2, c3, c4].iter().map(Value::to_string).collect();
        let events: Vec<(Option<&str>, &str)> = strs.iter().map(|s| (None, s.as_str())).collect();
        mock.push(MockResponse::sse(&events));
        let req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![weather_tool()]);
        let stream = chat(&mock).stream(req, &ctx()).await.unwrap();
        let deltas: Vec<StreamDelta> = stream.map(|d| d.unwrap()).collect().await;
        assert!(matches!(&deltas[0], StreamDelta::TextDelta { text } if text == "Let me "));
        let call_deltas: Vec<_> = deltas.iter().filter(|d| matches!(d, StreamDelta::ToolCallDelta { .. })).collect();
        assert_eq!(call_deltas.len(), 2);
        assert!(matches!(call_deltas[1], StreamDelta::ToolCallDelta { index: 1, id: Some(id), .. } if id == "call_get_weather_1"));
        assert!(deltas.iter().any(|d| matches!(d, StreamDelta::Usage { usage } if usage.total_tokens == Some(17))));
        assert!(matches!(deltas.last().unwrap(), StreamDelta::Finish { reason: Some(r), response_id: Some(i), response_model: Some(m) } if r == "stop" && i == "rid" && m == "mv"));

        let sent = mock.last_request().unwrap();
        assert_eq!(sent.url, "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse");
        assert_eq!(sent.header_value("accept"), Some("text/event-stream"));

        // Folding the stream yields a complete assistant message with signatures.
        let mock2 = MockTransport::new();
        mock2.push(MockResponse::sse(&events));
        let req = GenerationRequest::new(vec![Message::user("weather?")]).with_tools(vec![weather_tool()]);
        let r = collect_stream(chat(&mock2).stream(req, &ctx()).await.unwrap()).await.unwrap();
        assert_eq!(r.message.content.as_deref(), Some("Let me check."));
        assert_eq!(r.message.tool_calls.len(), 2);
        assert_eq!(r.message.tool_calls[0].id, "call_get_weather_0");
        assert_eq!(r.message.tool_calls[1].arguments, json!({"city": "Rome"}));
        assert_eq!(r.usage.unwrap().prompt_tokens, Some(11));
        assert_eq!(r.message.provider_data.unwrap()["gemini_thought_signatures"]["call_get_weather_0"], "SSIG");
    }

    #[tokio::test]
    async fn stream_thinking_deltas_when_thoughts_included() {
        let mock = MockTransport::new();
        let c = json!({"candidates": [{"content": {"parts": [{"text": "plan", "thought": true}, {"text": "done"}]}, "finishReason": "STOP"}]}).to_string();
        mock.push(MockResponse::sse(&[(None, c.as_str())]));
        let m = chat(&mock).with_include_thoughts(true);
        let deltas: Vec<StreamDelta> = m.stream(GenerationRequest::new(vec![Message::user("q")]), &ctx()).await.unwrap().map(|d| d.unwrap()).collect().await;
        assert!(matches!(&deltas[0], StreamDelta::ThinkingDelta { text, .. } if text == "plan"));
        assert!(matches!(&deltas[1], StreamDelta::TextDelta { text } if text == "done"));
        let body = mock.last_request().unwrap().json_body().unwrap();
        assert_eq!(body["generationConfig"]["thinkingConfig"]["includeThoughts"], true);
    }

    #[tokio::test]
    async fn stream_errors() {
        // HTTP error before streaming
        let mock = MockTransport::new();
        mock.push(MockResponse::json(429, json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow"}})));
        let e = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.err().unwrap();
        assert!(matches!(e, NexuraError::ProviderRateLimited { .. }));

        // truncated stream (no finishReason)
        let mock = MockTransport::new();
        let c = json!({"candidates": [{"content": {"parts": [{"text": "x"}]}}]}).to_string();
        mock.push(MockResponse::sse(&[(None, c.as_str())]));
        let r: Vec<Result<StreamDelta>> = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap().collect().await;
        assert!(matches!(r.last().unwrap(), Err(NexuraError::ProviderResponse { .. })));

        // in-stream error chunk
        let mock = MockTransport::new();
        let c = json!({"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}}).to_string();
        mock.push(MockResponse::sse(&[(None, c.as_str())]));
        let r: Vec<Result<StreamDelta>> = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap().collect().await;
        assert!(matches!(r.last().unwrap(), Err(NexuraError::ProviderServer { .. })));

        // blocked prompt chunk
        let mock = MockTransport::new();
        let c = json!({"promptFeedback": {"blockReason": "OTHER"}}).to_string();
        mock.push(MockResponse::sse(&[(None, c.as_str())]));
        let r: Vec<Result<StreamDelta>> = chat(&mock).stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap().collect().await;
        assert!(matches!(r.last().unwrap(), Err(NexuraError::ProviderContentFilter { .. })));
    }

    #[tokio::test]
    async fn cancelled_context_short_circuits() {
        let mock = MockTransport::new();
        let c = ExecutionContext::new();
        c.cancel.cancel();
        let e = chat(&mock).generate(GenerationRequest::new(vec![Message::user("x")]), &c).await.unwrap_err();
        assert!(matches!(e, NexuraError::Cancelled));
        assert!(mock.requests().is_empty());
    }

    #[test]
    fn rejects_cli_aliases_and_validates_capabilities() {
        let mock = MockTransport::new();
        assert!(GeminiChat::new("gemini-cli", GeminiConfig::api_key("k"), mock.clone().arc()).is_err());
        assert!(GeminiChat::new("", GeminiConfig::api_key("k"), mock.clone().arc()).is_err());
        let m = chat(&mock);
        assert_eq!(m.model_id(), "gemini:gemini-2.5-flash");
        assert!(m.capabilities().can_stream && m.capabilities().can_tools);
    }

    #[tokio::test]
    async fn extra_headers_and_safety_settings_passthrough() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})));
        let m = GeminiChat::new("gemini-2.5-flash", GeminiConfig::api_key("k").with_header("x-a", "1"), mock.clone().arc()).unwrap();
        let mut req = GenerationRequest::new(vec![Message::user("x")]);
        req.extra_headers.insert("x-b".into(), "2".into());
        let mut extra = serde_json::Map::new();
        extra.insert("safetySettings".into(), json!([{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}]));
        req.extra = Some(extra);
        m.generate(req, &ctx()).await.unwrap();
        let sent = mock.last_request().unwrap();
        assert_eq!(sent.header_value("x-a"), Some("1"));
        assert_eq!(sent.header_value("x-b"), Some("2"));
        assert_eq!(sent.json_body().unwrap()["safetySettings"][0]["threshold"], "BLOCK_ONLY_HIGH");
    }

    // ---- Vertex ---------------------------------------------------------------------------

    #[tokio::test]
    async fn vertex_generate_uses_bearer_and_regional_url() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"candidates": [{"content": {"parts": [{"text": "v"}]}, "finishReason": "STOP"}]})));
        let cfg = GeminiConfig::vertex("proj-1", "us-central1", Arc::new(StaticTokenProvider::new("TOK"))).with_quota_project("bill-proj");
        let m = GeminiChat::new("gemini-2.5-flash", cfg, mock.clone().arc()).unwrap();
        assert_eq!(m.model_id(), "vertex:gemini-2.5-flash");
        let r = m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
        assert_eq!(r.message.content.as_deref(), Some("v"));
        let sent = mock.last_request().unwrap();
        assert_eq!(
            sent.url,
            "https://us-central1-aiplatform.googleapis.com/v1/projects/proj-1/locations/us-central1/publishers/google/models/gemini-2.5-flash:generateContent"
        );
        assert_eq!(sent.header_value("authorization"), Some("Bearer TOK"));
        assert_eq!(sent.header_value("x-goog-user-project"), Some("bill-proj"));
        assert!(sent.header_value("x-goog-api-key").is_none());
    }

    #[tokio::test]
    async fn vertex_global_stream_url_and_403_hint() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(403, json!({"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "x"}})));
        let cfg = GeminiConfig::vertex("proj-1", "global", Arc::new(StaticTokenProvider::new("TOK")));
        let m = GeminiChat::new("gemini-2.5-flash", cfg, mock.clone().arc()).unwrap();
        let e = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.err().unwrap();
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        assert!(e.to_string().contains("proj-1"));
        assert!(!e.to_string().contains("TOK"));
        assert_eq!(
            mock.last_request().unwrap().url,
            "https://aiplatform.googleapis.com/v1/projects/proj-1/locations/global/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
    }

    #[tokio::test]
    async fn vertex_service_account_flow_end_to_end_with_refresh() {
        let (_k, pem) = test_support::test_key();
        let key_json = test_support::key_json(&pem, "https://oauth2.googleapis.com/token");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sa.json");
        std::fs::write(&path, key_json).unwrap();

        let mock = MockTransport::new();
        mock.route_always(Method::Post, "oauth2.googleapis.com/token", MockResponse::json(200, json!({"access_token": "SA-TOKEN", "expires_in": 3600})));
        mock.route_always(Method::Post, ":generateContent", MockResponse::json(200, json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})));
        let path_s = path.to_string_lossy().to_string();
        let env = move |k: &str| match k {
            "GOOGLE_APPLICATION_CREDENTIALS" => Some(path_s.clone()),
            "GOOGLE_CLOUD_LOCATION" => Some("europe-west4".to_string()),
            _ => None,
        };
        let cfg = GeminiConfig::vertex_from_env_with(env, mock.clone().arc()).unwrap();
        let m = GeminiChat::new("gemini-2.5-flash", cfg, mock.clone().arc()).unwrap();
        for _ in 0..2 {
            m.generate(GenerationRequest::new(vec![Message::user("x")]), &ctx()).await.unwrap();
        }
        let reqs = mock.requests();
        let token_calls = reqs.iter().filter(|r| r.url.contains("oauth2")).count();
        assert_eq!(token_calls, 1, "token cached across calls");
        let genreq = reqs.iter().find(|r| r.url.contains(":generateContent")).unwrap();
        assert_eq!(genreq.header_value("authorization"), Some("Bearer SA-TOKEN"));
        // project falls back to the key's project_id
        assert!(genreq.url.contains("/projects/key-project/locations/europe-west4/"));
        assert!(genreq.url.starts_with("https://europe-west4-aiplatform.googleapis.com/"));
    }

    #[test]
    fn vertex_from_env_requires_credentials() {
        let mock = MockTransport::new();
        assert!(GeminiConfig::vertex_from_env_with(|_| None, mock.arc()).is_err());
    }
}
