# nexura-cohere

Cohere v2 client for the Nexura Rust ecosystem: chat (with SSE streaming), embeddings and rerank.
All HTTP goes through `nexura_core::http::HttpTransport`, so tests use `MockTransport`.

```rust
use nexura_cohere::{CohereChat, CohereConfig, CohereEmbeddings, CohereRerank, Reranker};
use nexura_core::prelude::*;

let chat = CohereChat::new(CohereConfig::builder("command-a-03-2025").build()?); // COHERE_API_KEY
let resp = chat.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;

let emb = CohereEmbeddings::new(CohereConfig::builder("embed-v4.0").build()?).with_output_dimension(512);
let vecs = emb.embed(&["a".into()], EmbedPurpose::Document, &ExecutionContext::new()).await?;

let rr = CohereRerank::new(CohereConfig::builder("rerank-v3.5").build()?);
let ranked: Vec<(usize, f32)> = rr.rerank("query", &docs, Some(3)).await?; // also via the `Reranker` trait
```

## Features

- `CohereChat` (`ChatModel`) over `POST {base}/v2/chat`, `Authorization: Bearer`, `X-Client-Name`.
  Messages: system, user (string or text/`image_url` blocks; base64 -> data URI), assistant
  (`tool_calls` + `tool_plan`, replayed `thinking` blocks), tool (`tool_call_id`, text block content).
  Tools in function format (`strict_tools` when any tool is strict); `tool_choice` `REQUIRED`/`NONE`
  (a named tool restricts `tools` to that tool and sets `REQUIRED`); structured output as
  `response_format: {type: json_object, json_schema}` (rejected together with tools, as documented);
  `max_tokens`, `temperature`, `p`, `k`, `seed`, `stop_sequences` (max 5), `frequency_penalty`,
  `presence_penalty`, `thinking: {type: enabled, token_budget}` from `thinking_budget_tokens`; `extra`
  merged last.
- Responses: text/thinking blocks, `tool_calls`, `tool_plan` (used as content when no text),
  `finish_reason` -> `stop|length|tool_calls|error|timeout`, usage from `tokens` with `billed_units`
  as fallback. Reasoning is kept in `provider_data["cohere_thinking"]`.
- Streaming: `message-start`, `content-start/delta/end`, `tool-plan-delta`, `tool-call-start/delta/end`,
  `message-end` (finish reason + usage). Events are dispatched on the JSON `type` field.
- `CohereEmbeddings` (`EmbeddingModel`) over `/v2/embed`: `input_type` `search_document`/`search_query`
  from `EmbedPurpose`, `embedding_types: ["float"]`, batches of at most 96 texts, optional
  `output_dimension` / `truncate`, usage from `meta.billed_units.input_tokens`.
- `CohereRerank` over `/v2/rerank` with `rerank(query, documents, top_n) -> Vec<(index, score)>` and the
  local `Reranker` trait.
- Errors: 401/403 auth, 429 rate limit (retry-after; trial/quota wording non-retryable), 5xx server,
  over-length 400/422 context length, other 4xx client; API key redacted.

## Verified vs not

Endpoints and fields were checked against <https://docs.cohere.com/reference/chat>,
<https://docs.cohere.com/reference/chat-stream>, <https://docs.cohere.com/reference/embed> and
<https://docs.cohere.com/reference/rerank>. 27 unit tests over `MockTransport` assert exact request
URLs, headers and bodies and stream assembly. Nothing was run against the live API.

## Not supported

`documents`/citations, `safety_mode`, logprobs, image embeddings (`inputs`), non-float embedding types
(use `extra`-style raw calls if needed); the docs' `tool-call` examples place the plan in a
`thinking` block in one place and `tool_plan` in another, both are handled.
