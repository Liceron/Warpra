# nexura-ollama

Ollama native API client (`/api/chat`, `/api/embed`, `/api/tags`) for the Nexura Rust ecosystem.

```rust
use nexura_ollama::{OllamaChat, OllamaConfig, OllamaEmbeddings};
use nexura_core::prelude::*;

// Base URL: explicit > OLLAMA_HOST > http://localhost:11434. OLLAMA_API_KEY -> bearer (Ollama cloud).
let chat = OllamaChat::new(OllamaConfig::builder("llama3.2").keep_alive("10m").option("num_ctx", 8192).build()?);
let resp = chat.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;
let models = chat.list_models().await?; // GET /api/tags
let cloud = OllamaConfig::builder("gpt-oss:120b").cloud().api_key("...").build()?; // https://ollama.com
```

## Features

- `OllamaChat` over `POST /api/chat`: messages with base64 `images`, assistant `tool_calls` with
  `arguments` as an object, `tool` messages with `tool_name` (resolved from the originating call id),
  `thinking` replay; `tools`; `format` = JSON schema for structured output; `options`
  (`temperature`, `top_p`, `top_k`, `seed`, `num_predict`, `stop`, penalties, plus configured defaults such
  as `num_ctx`); `think` from `reasoning_effort` (`low|medium|high|max`, `minimal`->`low`, `none`->false)
  or `thinking_budget_tokens` (-> true); `keep_alive`; `extra` merged last.
- Ollama sends no tool-call ids: ids `call_<12 hex>` are synthesized (a server-provided `id` is kept).
- Responses: `message.content`, `message.thinking` (-> `provider_data["ollama_thinking"]`),
  `done_reason`, usage from `prompt_eval_count`/`eval_count`; finish reason `tool_calls` when calls exist.
- NDJSON streaming through `nexura_core::http::ndjson_stream`; the `done: true` line carries usage and
  `done_reason`; an `{"error": ...}` line or a missing `done` line is an error.
- `OllamaEmbeddings` over `POST /api/embed` (`input` array, `dimensions`, `truncate`, `keep_alive`).
- `list_models()` -> `Vec<OllamaModelInfo>`.
- Errors: 401/403 auth, 429 rate limit, 5xx server, over-length 400 context length, other 4xx client
  (404 model not found); bearer token redacted.

## Verified vs not

Fields were checked against <https://github.com/ollama/ollama/blob/main/docs/api.md>. 20 unit tests over
`MockTransport` assert exact URLs, bodies, headers and stream assembly. Not run against a live server.
The Ollama cloud host and bearer scheme (`https://ollama.com`) come from the integration spec and were
not confirmed in the API reference.

## Not supported

`tool_choice` Required/Tool (Ollama has none; returns a capability error), URL/file-id images,
multimodal `/api/embed` inputs, `/api/show`, `/api/pull` and model management.
