# nexura-openai

OpenAI Chat Completions, Responses API and Embeddings clients for the Nexura Rust ecosystem, plus
config presets for OpenAI-compatible providers, and a data-driven catalogue of 112 providers. All I/O goes through
`nexura_core::http::HttpTransport`; tests use `MockTransport` (no network, no keys).

```rust
use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message};
use nexura_openai::{OpenAIChat, OpenAIConfig, Preset};

let cfg = OpenAIConfig::from_env(Preset::Groq)?;          // reads GROQ_API_KEY
let model = OpenAIChat::new(cfg, "llama-3.3-70b-versatile");
let resp = model.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;
```

## Features
- `OpenAIChat` (`POST {base}/chat/completions`): messages (system/user/assistant tool calls/tool
  results), image/PDF/audio/text attachments, tools, `tool_choice`, `parallel_tool_calls`,
  `response_format` json_schema (strict only when the schema is strict-compatible),
  `max_completion_tokens` (OpenAI/Azure) vs `max_tokens` (others), sampling params, `reasoning_effort`,
  `user`, `extra` merged last, per-request headers. Responses: text, tool calls with raw arguments,
  refusals, `reasoning_content`, usage incl. cached and reasoning tokens. Streaming via SSE with
  `stream_options.include_usage`, interleaved tool-call deltas, `[DONE]`, refusals, in-stream errors,
  cancellation.
- `OpenAIResponses` (`POST {base}/responses`): `function_call` / `function_call_output` items, reasoning
  items kept in `Message.provider_data["openai_output_items"]` and replayed (also from streamed turns),
  `store:false` + `include: reasoning.encrypted_content` when reasoning is requested, streaming events.
- `OpenAIEmbeddings` (`POST {base}/embeddings`): configurable batching, `dimensions`, index-ordered
  results, summed usage, extra body fields.
- Media models (`src/media/`), all built from `OpenAIConfig` (auth, headers, timeout, Azure URLs): `OpenAIImages`
  (`images/generations` JSON, `images/edits` multipart with `image`/`image[]`/`mask`), `OpenAISpeech`
  (`audio/speech`, response body streamed, content type from the response header else the format),
  `OpenAITranscription` (`audio/transcriptions` and `/audio/translations` multipart; json/verbose_json parsed,
  text/srt/vtt kept raw in `formatted`), `OpenAIModeration` (`moderations`, strings or typed parts).
  `ProviderSpec` flags `images`, `speech`, `transcription`, `moderation` (default false) gate the
  `from_spec(_with)` constructors. Flagged: `groq` (speech, transcription), `together_ai` (images),
  `deepinfra` (images, speech, transcription). Azure OpenAI has no moderations route.
- Error mapping (`map_error_response`): 401/403 auth, 429 rate limit (quota codes -> quota exceeded,
  `Retry-After`), context length, content filter, other 4xx client, 5xx server. Keys and
  `sk-`/`Bearer` tokens are redacted and bodies truncated.
- `OpenAIConfig` + `Preset`: openai, azure_openai (`/openai/deployments/{d}/...?api-version=`, `api-key`),
  groq, mistral, deepseek, xai, together, fireworks, openrouter (HTTP-Referer / X-Title), perplexity,
  cerebras, nvidia_nim, huggingface_router, sarvam (`api-subscription-key`, chat only), lm_studio, vllm,
  ollama_openai_compat, litellm_proxy, generic. `from_env(preset)` reads the conventional variable
  (`OPENAI_API_KEY`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY`,
  `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`, `OPENROUTER_API_KEY`, `PERPLEXITY_API_KEY`,
  `CEREBRAS_API_KEY`, `NVIDIA_API_KEY`, `HF_TOKEN`, `SARVAM_API_KEY`, `AZURE_OPENAI_API_KEY` +
  `AZURE_OPENAI_ENDPOINT`, ...). Capabilities are per preset (e.g. Sarvam: no tools/embeddings).

## Provider catalogue (112 providers, data driven)
`ProviderCatalog::builtin()` merges two JSON files into 112 `ProviderSpec` rows: the 46 LiteLLM
JSON providers (`data/litellm_openai_like_providers.json`, vendored, MIT, LiteLLM commit 3fa4bbac) and
66 rows authored here from LiteLLM's provider classes (`data/nexura_openai_compatible_providers.json`).
Fifteen of the authored rows (`groq`, `mistral`, `deepseek`, `xai`, `together_ai`, `fireworks_ai`, `openrouter`,
`perplexity`, `cerebras`, `nvidia_nim`, `huggingface`, `lm_studio`, `hosted_vllm`, `litellm_proxy`, `openai_like`)
overlap the hand-written `Preset`s and follow LiteLLM's slugs, env names and bases instead.

```rust
use nexura_openai::{OpenAIChat, OpenAIEmbeddings, ProviderCatalog, SpecOptions};

let cat = ProviderCatalog::builtin();                       // &'static, parsed once
let spec = cat.get("together_ai").unwrap();                 // slug or alias
let chat = OpenAIChat::from_spec(spec, "meta-llama/Llama-3.3-70B-Instruct-Turbo", |k| std::env::var(k).ok())?;
let chat = OpenAIChat::from_spec_with(spec, "m", SpecOptions { drop_params: true, ..Default::default() }, |k| std::env::var(k).ok())?;
let emb = OpenAIEmbeddings::from_spec(spec, "m2-bert-80M-8k-retrieval", |k| std::env::var(k).ok())?; // Capability error if the spec has no embeddings
for s in cat.iter() { /* register s.slug and s.aliases, s.embeddings tells which get an embeddings model */ }
```
Credentials follow LiteLLM: explicit key/base, then the env lists in order, then the default (a missing
required key or base is a `NexuraError::Config` naming the variables). With a spec attached, chat requests
run the spec pipeline: unsupported parameters and values outside `accepted_values` raise
`NexuraError::Validation` unless `drop_params` is set (then they are dropped), parameter renames
(`param_mappings`, `openai_like` base class), temperature constraints, message flattening, reasoning-effort
rounding, per-model base URLs, auth variants (Azure AI `api-key`, `Authorization: Token`, Snowflake token type),
account-id URLs (Cloudflare, Snowflake) and the Databricks workspace base. See `src/spec.rs` for every field.

| provider (alias) embeddings | provider (alias) embeddings | provider (alias) embeddings |
|---|---|---|
| `abliteration`: no | `aiand`: no | `aihubmix`: no |
| `apertis`: no | `assemblyai`: no | `charity_engine`: no |
| `chutes`: no | `cognition`: no | `coralbricks`: no |
| `cortecs`: no | `crusoe`: no | `darkbloom`: no |
| `empiriolabs`: yes | `gmi`: no | `helicone`: no |
| `hostinger_router`: yes | `huawei_maas`: no | `inferenceapis`: no |
| `kyma`: no | `libertai`: no | `llamagate`: no |
| `meta`: no | `nano-gpt`: no | `neosantara`: no |
| `openinfer`: no | `parasail`: no | `perplexity_orchestrator`: no |
| `pinstripes`: no | `poe`: no | `prism`: no |
| `publicai`: no | `refuseless`: no | `reka`: no |
| `resetdata`: no | `sail`: no | `sarvam`: no |
| `scaleway`: no | `scx-ai`: no | `streamlake`: no |
| `synthetic`: no | `tensormesh`: no | `veniceai`: no |
| `vispark`: no | `wally`: no | `xiaomi_mimo`: no |
| `zerogpu`: no | `ai21` (alias `ai21_chat`): no | `aiml`: no |
| `amazon_nova`: no | `anyscale`: no | `azure_ai`: yes |
| `baseten`: no | `bigmodel`: no | `cerebras`: no |
| `clarifai`: no | `clf_ai_gateway`: no | `cloudflare`: yes |
| `codestral`: no | `cometapi`: yes | `compactifai`: no |
| `dashscope`: yes | `databricks`: yes | `datarobot`: no |
| `deepinfra`: no | `deepseek`: no | `docker_model_runner`: no |
| `empower`: no | `featherless_ai`: no | `fireworks_ai`: yes |
| `friendliai`: no | `galadriel`: no | `github`: no |
| `gradient_ai`: no | `groq`: no | `heroku`: no |
| `hosted_vllm`: yes | `huggingface`: no | `hyperbolic`: no |
| `inception`: no | `lambda_ai`: no | `lemonade`: no |
| `litellm_proxy`: yes | `llamafile`: yes | `lm_studio`: yes |
| `maritalk`: no | `meta_llama`: no | `minimax`: no |
| `mistral`: yes | `modelscope`: no | `moonshot`: no |
| `morph`: no | `nadir`: no | `nebius`: yes |
| `novita`: no | `nscale`: no | `nvidia_nim`: yes |
| `openai_like`: yes | `openrouter`: yes | `ovhcloud`: yes |
| `perplexity`: yes | `qwen_ai_platform`: yes | `qwencloud`: yes |
| `sambanova`: yes | `snowflake`: no | `tencent`: no |
| `together_ai`: yes | `v0`: no | `vercel_ai_gateway`: yes |
| `volcengine`: yes | `wandb`: no | `xai`: no |
| `zai`: no |  |  |

## Verified vs not
- Verified by 122 mock-transport unit tests (72 pre-existing + catalogue, spec pipeline, URL and 35 provider scenarios): request JSON/headers/URLs, response and stream parsing,
  error mapping, Azure URL shape, Responses round trip with reasoning items, embeddings batching.
- Base URLs for Groq, Together, Cerebras were checked against vendor docs on 2026-11-25. The other
  non-OpenAI presets follow the integration spec and were not re-verified; Perplexity's current docs
  point at an `orchestrator/v1` base, so check `OpenAIConfig::perplexity` before relying on it.
- Never run against live endpoints.
- Catalogue rows follow the LiteLLM Python classes (checked against `get_llm_provider_logic.py` and the
  provider `transformation.py` files, not the spec table where they differ). Differences found: CometAPI reads
  `COMETAPI_KEY` and `COMETAPI_BASE_URL` first; `aiml` has no `AIMLAPI_KEY` fallback and its base ends in `/v1`;
  `DATABRICKS_API_BASE` is used as given (no `/serving-endpoints` appended); DataRobot's key defaults to
  `fake-api-key`; Azure AI uses the `api-key` header on `services.ai.azure.com` hosts too; content-list flattening
  has no separator while the text-only join uses `\n`; `qwencloud` and `qwen_ai_platform` fall back to
  `DASHSCOPE_API_KEY`; Volcengine key/base env order differs between its resolver and its transformation files;
  Cloudflare's `CLOUDFLARE_ACCOUNT_ID` is not a base variable but builds the base; the spec table lists
  `snowflake` embeddings as OpenAI-shaped but they use `cortex/inference:embed`, so the row has none.
- Not modelled: per-model catalogue lookups (tools and reasoning support are assumed unless a row says
  otherwise), response-side rewrites (cost, model prefixes), Anthropic/Messages routes, OAuth M2M (Databricks),
  Entra tokens (Azure AI), `ragflow`, `oobabooga`, `opencode_go`, `bedrock_mantle`, `sagemaker_chat`,
  `github_copilot`, `text-completion-*` FIM routes, OpenRouter attribution headers, nvidia per-model allow-lists.
- Chat Completions streams only the first choice (`n > 1` is ignored). `top_k` and thinking budgets are
  ignored; Responses ignores stop/seed/penalties.
