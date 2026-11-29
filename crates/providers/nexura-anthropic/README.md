# nexura-anthropic

Anthropic Messages API client for the Nexura Rust ecosystem. `AnthropicChat` implements
`nexura_core::model::ChatModel` over `POST {base}/v1/messages` and is a port of the Python
`nexura_agents.providers.anthropic` provider (plus the behaviours the LangChain Anthropic
partner covers).

```rust
use nexura_anthropic::{AnthropicChat, AnthropicConfig};
use nexura_core::prelude::*;

let model = AnthropicChat::new(
    AnthropicConfig::builder("claude-sonnet-4-5")   // key from ANTHROPIC_API_KEY
        .default_max_tokens(2048)
        .beta("some-beta-flag")
        .build()?,
);
let mut req = GenerationRequest::new(vec![Message::system("Be brief."), Message::user("hi")]);
req.thinking_budget_tokens = Some(2000);
let resp = model.generate(req, &ExecutionContext::new()).await?;
```

## Features

- Headers `x-api-key`, `anthropic-version: 2023-06-01`, optional comma-joined `anthropic-beta`
  (configured betas plus automatic `files-api-2025-04-14` when a `file_id` attachment is sent).
- Request mapping: top-level `system` (joined; block form with `cache_control` when caching),
  consecutive same-role merge, tool results as user `tool_result` blocks (`is_error`),
  assistant `tool_use` blocks, image/document blocks (base64, URL, Files API id; text files
  become text documents), `tools[].input_schema`, `tool_choice` (`auto`/`any`/`none`/`tool`),
  `disable_parallel_tool_use`, `max_tokens` (default 4096), `temperature`/`top_p`/`top_k`/
  `stop_sequences`, `thinking` from `thinking_budget_tokens` (validated like Python: >=1024,
  < max_tokens, temperature 1, no forced tools), `reasoning_effort` -> `output_config.effort`
  on supporting models, `metadata.user_id`, `extra` merged last (clashes are rejected).
- Models that reject sampling params (`supports_sampling`) have `temperature`/`top_p` dropped.
- Extended thinking round trip: thinking and redacted_thinking blocks (with signatures) are kept
  verbatim in `Message::provider_data["anthropic_thinking"]` (an array of the raw blocks) and
  re-sent first in the assistant turn on later requests. Works for both `generate` and `stream`.
- Structured output (`schema`/`schema_name`): native `output_config.format` on Claude 4.5+
  (works with tools and streaming) or, on older models / `StructuredOutputMode::Tool`, a forced
  tool named after `schema_name` (default `structured_output`) whose input is unwrapped to JSON
  text content. Non-object schemas are wrapped as `{"value": X}` and unwrapped again. Schemas JSON
  outputs cannot express (maps) fall back to the forced tool.
- Prompt caching from `CachePolicy`: one breakpoint on the system prompt (or the last tool when
  there is no system prompt), plus a breakpoint on the last block of each message listed in
  `breakpoints` (max four total; the latest are kept). `ttl` is `"5m"` or `"1h"`.
- Responses: text, `tool_use` -> `ToolCall` (`raw_arguments` = JSON of the input), `stop_reason`
  -> `finish_reason` (`stop`, `tool_calls`, `length`, `refusal`, `pause_turn`), usage with
  `prompt_tokens = input + cache_creation + cache_read`.
- Streaming SSE: `message_start`, `content_block_start/delta/stop` (text, tool_use, thinking,
  redacted_thinking; `text_delta`, `input_json_delta`, `thinking_delta`, `signature_delta`),
  `message_delta`, `message_stop`, `ping`, mid-stream `error`. Tool call index is the content
  block index mapped to a dense 0-based tool index. Thinking arrives as `ThinkingDelta` and the
  completed blocks as a cumulative `ProviderData` delta, so `collect_stream` yields a message
  that round-trips. Cancellation via `ExecutionContext::cancel`.
- Errors: 401/403 -> `ProviderAuth`; 429 -> `ProviderRateLimited` (with `retry-after`); 5xx
  including 529 overloaded -> `ProviderServer`; 400/413/422 with "prompt is too long" (and
  similar) -> `ProviderContextLength`; content-filter codes -> `ProviderContentFilter`; other 4xx
  -> `ProviderClient { code = error.type }`. Keys (`sk-ant-...` and the configured key) are
  redacted from messages.

## Verified vs not

Verified by 67 unit/integration tests over `MockTransport` (exact request JSON/headers/URL,
two-turn tool loop with thinking round trip, interleaved streaming, error mapping). Not verified
against the live API (no network or keys in CI); event and field names follow the Anthropic docs
and the Python provider.

## Not supported

- Claude on Vertex AI and Claude on Bedrock URL/body variants: the Python provider has none
  (Bedrock lives in `nexura-bedrock`).
- Server-tool blocks (`server_tool_use`, web search results, code execution), citations and
  MCP connector blocks are ignored in responses and not replayed.
- Token counting (`/v1/messages/count_tokens`), batches and the Files API upload endpoints.

## Claude on Google Vertex AI

`AnthropicChat::new_vertex(cfg, VertexConfig)` talks to
`POST https://{region}-aiplatform.googleapis.com/v1/projects/{p}/locations/{r}/publishers/anthropic/models/{model}:rawPredict`
(`:streamRawPredict` when streaming; `global` -> `aiplatform.googleapis.com`, `us`/`eu` -> `aiplatform.{geo}.rep.googleapis.com`).
The body is the normal Messages body without `model` plus `"anthropic_version": "vertex-2023-10-16"`;
auth is `Authorization: Bearer <token>` from a pluggable `TokenSource` (no `x-api-key`, no
`ANTHROPIC_API_KEY` lookup; `anthropic-beta` stays a header). Response and SSE decoding are the
regular Messages ones. Docs: <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude>.

```rust
use std::sync::Arc;
use nexura_anthropic::{AnthropicChat, AnthropicConfig, StaticToken, VertexConfig};

let cfg = AnthropicConfig::builder("claude-sonnet-4-5@20250929").for_vertex().build()?;
let model = AnthropicChat::new_vertex(cfg, VertexConfig::new("my-project", "us-east5", Arc::new(StaticToken::new(token))));
```

`TokenSource` is implemented by any `Fn() -> TokenFuture` closure, so `nexura-gemini`'s
`vertex_token_source(provider)` plugs in without either crate depending on the other.
Verified (MockTransport): URL, headers, body, streaming, Google-shaped error bodies, token redaction.
Not verified live. Request `labels` (a header in LiteLLM) are not implemented.
