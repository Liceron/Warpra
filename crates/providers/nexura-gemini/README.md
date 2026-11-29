# nexura-gemini

Google Gemini (AI Studio) and Vertex AI client for the Nexura Rust framework. Implements
`nexura_core::ChatModel` and `nexura_core::EmbeddingModel`; all HTTP goes through
`nexura_core::http::HttpTransport`, so everything is testable with `MockTransport`.

## Example

```rust,no_run
use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message};
use nexura_core::http::ReqwestTransport;
use nexura_gemini::GeminiChat;

# async fn run() -> nexura_core::Result<()> {
// AI Studio: reads GEMINI_API_KEY (or GOOGLE_API_KEY)
let model = GeminiChat::from_env("gemini-2.5-flash", ReqwestTransport::shared())?;
let resp = model
    .generate(GenerationRequest::new(vec![Message::user("Hello")]), &ExecutionContext::new())
    .await?;
println!("{}", resp.message.text());

// Vertex AI: GOOGLE_APPLICATION_CREDENTIALS (service-account key), GOOGLE_CLOUD_PROJECT,
// GOOGLE_CLOUD_LOCATION (default "global")
let vertex = GeminiChat::vertex_from_env("gemini-2.5-flash", ReqwestTransport::shared())?;
# let _ = vertex; Ok(()) }
```

Explicit Vertex configuration:

```rust,ignore
let cfg = GeminiConfig::vertex("my-project", "us-central1", Arc::new(StaticTokenProvider::new(token)))
    .with_quota_project("billing-project");
```

## Features

- `GeminiChat`: `:generateContent` and `:streamGenerateContent?alt=sse`; system instruction,
  user/model roles, `text` / `inlineData` / `fileData` parts, `functionCall` / `functionResponse`,
  `tools.functionDeclarations` with JSON Schema converted to Gemini's schema subset,
  `toolConfig.functionCallingConfig` (AUTO / ANY / NONE + `allowedFunctionNames`),
  `generationConfig` (max tokens, temperature, topP, topK, stop sequences, seed, penalties),
  structured output (`responseMimeType` + `responseSchema`, or `responseJsonSchema` via
  `with_response_json_schema`), `thinkingConfig` (`thinkingBudget`, `thinkingLevel` from
  `reasoning_effort`, `includeThoughts` via `with_include_thoughts`), `safetySettings` and any
  other body field via `GenerationRequest.extra` (merged last; `generationConfig` merges deeply).
- Tool-call ids: Gemini issues none, so calls get stable synthetic ids `call_{name}_{n}`
  (n = function-call ordinal in the response/stream). Synthetic ids are never sent back; a
  Gemini-issued `id` is echoed. Results are matched by function name and order; consecutive
  results are merged into one user turn.
- `thoughtSignature`s are kept in `Message.provider_data` (`gemini_thought_signatures`: call id
  to signature; `gemini_text_signature`) and replayed on later turns, also for streamed turns
  (emitted as `StreamDelta::ProviderData`). Gemini 3+ models get Google's
  `skip_thought_signature_validator` on an unsigned first call (configurable).
- Thought summaries (`thought: true` parts) become `ThinkingDelta`s / `provider_data["thinking"]`,
  never answer text.
- Usage: prompt / candidates + thoughts / total / cached / reasoning tokens. `responseId`,
  `modelVersion`, finish reason mapping (`MAX_TOKENS` to `length`, safety family to
  `content_filter`).
- Blocked prompt (`promptFeedback.blockReason`) and answers withheld by safety finish reasons
  raise `ProviderContentFilter`.
- Errors: 400 INVALID_ARGUMENT (client / context length), invalid API key (400 `API_KEY_INVALID`),
  401/403 to `ProviderAuth` (Vertex adds project/IAM hints), 429 RESOURCE_EXHAUSTED with
  `RetryInfo` / `Retry-After` and quota (per-day) detection, 5xx server errors. Keys and tokens
  are redacted from messages.
- `GeminiEmbeddings`: AI Studio `:batchEmbedContents` (taskType from `EmbedPurpose`,
  `outputDimensionality`, 100 per request) and Vertex `:predict` (`instances[{content,task_type}]`,
  `parameters.outputDimensionality`; token counts from `statistics`). Vertex batches 1 text per
  request for `gemini-embedding-*` and 5 for other models (override with `with_max_batch`).
- Vertex: base `https://{location}-aiplatform.googleapis.com/v1/projects/{p}/locations/{l}/publishers/google`
  (`global` uses `aiplatform.googleapis.com`), `Authorization: Bearer`, optional
  `x-goog-user-project`. `TokenProvider` trait with `StaticTokenProvider` and
  `ServiceAccountTokenProvider` (RS256 JWT with `rsa` + `sha2`, POST to the token URI, cached and
  refreshed 60 s before expiry).

## Vertex partner models, rerank and multimodal embeddings

- `VertexMaasChat::new(model, GeminiConfig::vertex(..), transport)`: Llama, DeepSeek, Qwen, gpt-oss,
  MiniMax, Kimi, GLM and Gemma MaaS models over the OpenAI-compatible
  `POST {host}/v1/projects/{p}/locations/{l}/endpoints/openapi/chat/completions` (`model` is the full
  `publisher/model-maas` id; `global` -> `aiplatform.googleapis.com`, `us`/`eu` ->
  `aiplatform.{geo}.rep.googleapis.com`). The wire format is delegated to `nexura-openai`
  (new dependency; it only depends on `nexura-core`, so there is no cycle) and a fresh bearer token is
  fetched per call. `is_openapi_maas_model(id)` mirrors LiteLLM's prefix routing.
  Docs: <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/call-open-model-apis>.
- `VertexRerank::new(model, config, transport)`: Discovery Engine
  `POST https://discoveryengine.googleapis.com/v1/projects/{p}/locations/{global|us|eu}/rankingConfigs/default_ranking_config:rank`
  as a `RerankModel` (record id = input index, `ignoreRecordDetailsInResponse`, normalised through
  `RerankResult::normalize`; no usage is fabricated). Docs:
  <https://docs.cloud.google.com/generative-ai-app-builder/docs/reference/rest/v1/projects.locations.rankingConfigs/rank>.
- `VertexMultimodalEmbeddings` (`multimodalembedding@001`): one instance per request, `embed` for texts
  (4 in parallel, ordered) and `embed_input` for text/image/video combinations.
  Docs: <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api>.
- `vertex_token_source(provider)`: closure adapter so `nexura-anthropic`'s
  `AnthropicChat::new_vertex` can reuse this crate's service-account tokens. `nexura-anthropic` is
  only a dev-dependency here (for the fit test); neither crate depends on the other at runtime.

Verified with MockTransport only. Not implemented: Mistral/Codestral and AI21 Jamba `rawPredict`
partner models, request labels, the title/`autoTruncate` options of text embeddings.

## Verified vs not verified

Verified by unit tests against `MockTransport` (no network): request/response JSON for every
feature above, multi-turn function calling, SSE streaming with function calls and usage, JWT
structure and signature (test key generated in-test), token caching and refresh, error mapping,
schema conversion.

Not verified against live Google endpoints (no live calls were made): wire behaviour was
written from the Python SDK and the public docs. The Vertex `gemini-embedding-001` one-text
limit and the `thinkingLevel` mapping come from current docs and may change. Application Default
Credentials beyond a service-account key file (gcloud user login, metadata server) are not
implemented; pass a custom `TokenProvider` for those.
