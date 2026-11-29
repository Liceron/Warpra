# nexura-llm

Model-layer glue for the Nexura Rust ecosystem (the Rust counterpart of Python `nexura_agents.models`,
`usage` and `limits`). Built on the `nexura-core` contracts (`ChatModel`, `EmbeddingModel`, `Budget`,
`ExecutionContext`). It contains **no provider clients**: provider crates implement `ChatModel` and
register a constructor; an umbrella crate wires them up.

```rust
use std::{sync::Arc, time::Duration};
use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message, ToolCall};
use nexura_llm::fake::{FakeChatModel, Response};
use nexura_llm::{BudgetLimits, ChatModelExt, MemoryCache, RetryPolicy, SharedBudget};

let model = FakeChatModel::new(vec![
        Response::server_error(503),
        Response::tool_calls(vec![ToolCall::new("c1", "search", serde_json::json!({"q": "rust"}))]),
        Response::text("done").with_tokens(120, 8),
    ])
    .with_timeout(Duration::from_secs(60))   // innermost: bounds one attempt
    .with_budget()                           // admit / settle per attempt
    .with_retry(RetryPolicy::default())      // retry transient failures
    .with_cache(Arc::new(MemoryCache::new(256)));

let budget = SharedBudget::with_limits(BudgetLimits::cost(1.00).and_tokens(200_000))?;
let ctx = ExecutionContext::new().with_budget(budget);
let reply = model.generate(GenerationRequest::new(vec![Message::user("hi")]), &ctx).await?;
```

## Features

| Area | Items |
| --- | --- |
| Test fakes | `FakeChatModel` / `ScriptedModel` (scripted text, tool calls, errors, mid-stream failures, delays on tokio time, request recording, handler mode, realistic delta streaming), `FakeEmbeddings` (SHA-256 token-hash vectors, any dimension) |
| Wrappers | `RetryingModel`, `FallbackModel`, `RateLimitedModel` + `RateLimiter`, `TimeoutModel`, `BudgetedModel`, `CachingModel` + `ResponseCache`/`MemoryCache`, `MeteredModel`, `RetryingEmbeddings`, `BudgetedEmbeddings`, fluent `ChatModelExt` |
| Usage accounting | `PriceTable` (JSON loadable, `Option` costs with `CostBasis`), `UsageLedger` (by run / agent / model), `SharedBudget` (reserve-before-dispatch, hierarchical, implements `nexura_core::Budget`) |
| Settings | `ModelSettings` (validation, merge, apply onto `GenerationRequest`), `UsageLimits` |
| Registry | `parse_model_string`, `ModelRegistry`, global `init_chat_model` / `init_embedding_model`, built-in offline `fake:` provider and bare `test` |

## Semantics worth knowing

* **Retry** retries only `NexuraError::is_retryable()` errors (override with `RetryPolicy::retry_if`), honours
  `retry_after` (capped by `max_delay`), uses exponential backoff with equal jitter by default (`Jitter::None` for
  deterministic tests), and waits are cancellable. A stream is retried only while nothing has been delivered.
* **Fallback** follows Python: provider/transport errors move to the next model, authentication errors never do,
  cancellation/validation/budget errors never do, and streams fall back only before the first delta. If every
  model failed, a single `NexuraError::Other` lists each failure.
* **RateLimiter** is the Python sliding-window limiter (concurrency cap, requests per minute, reported tokens per
  minute), not a refilling token bucket. Token usage is only known after a call, so in-flight calls may overshoot.
* **Timeout** maps expiry to `ProviderTimeout` (retryable). For streams it is time-to-first-delta plus an idle
  timeout between deltas.
* **BudgetedModel** does what Python `BaseProvider` does: `admit(estimate_tokens)` before dispatch, `settle` after;
  errors, cancellation and dropped futures/streams settle with `failed = true`; streams settle with the latest
  usage delta. Without a budget in the context it is a pass-through.
* **SharedBudget** reserves estimated cost and tokens at every level of its scope chain atomically and refuses with
  `BudgetExceeded` when committed + reserved + estimate would exceed a limit. Settlement charges actual priced usage
  when prompt and completion counts were reported, otherwise keeps the larger of the estimate and what was
  reported (unknown is never free). Under a cost limit an unpriced model is refused. `FailurePolicy::Release`
  (default) releases failed calls, still charging any usage they reported; `RetainEstimate` is Python's
  conservative in-flight rule.
* **Cost** is `Option`: unpriced model or no usage gives `None`; partial usage gives a `LowerBound` or
  `UpperBound`, never a silent guess. Money is integer 1e-8 USD units internally.
* **CachingModel** keys on the canonical JSON digest of model id + request (ignoring timeout, headers and the
  provider cache hint), never caches errors, returns zero usage on hits, and replays hits as streams.
* Recommended stack order (inner to outer): `with_timeout`, `with_budget`, `with_rate_limit`, `with_retry`, `with_cache`.

## Verified vs not

Verified by unit tests (no network, tokio paused-time where timing matters): everything above, including retry
counts and exact backoff durations, fallback order, budget refusal and settlement through the real `SharedBudget`,
rate-limit waiting, streaming through every wrapper, cache hits/TTL/LRU, price math, JSON price tables, settings
validation, registry behaviour.

Not verified or not provided: behaviour against real providers (none are used here); pricing numbers beyond the six
reference entries copied from the Python SDK's `create_operator_standard_pricing_table()` (2026-10-01); persistence of
ledger or budget state (everything is in memory); reservation expiry timeouts; context-length history trimming in
the retry wrapper; FX conversion.
