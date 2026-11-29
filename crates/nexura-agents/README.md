# nexura-agents

Rust port of the core of the Nexura agent SDK: `Agent` + `Runner`, tools, handoffs, guardrails,
hooks, human-in-the-loop approvals, sessions, history processors, teams (sequential, parallel, loop,
group chat, router, supervisor) with signed whole-team interruptions, durable runs with crash recovery
(checkpoints, execution journal, leases, journaled approval claims, hook gates, guardrail verdicts) and
long-term memory. Everything is
async on tokio and built on the contracts in `nexura-core` (`ChatModel`, `Tool`, `Message`,
`Usage`, `ExecutionContext`, canonical JSON digests). No network code lives here: models come from
whatever implements `ChatModel` (provider crates, `nexura-llm`, or the scripted model used in the
tests).

## Example

```rust
use nexura_agents::{Agent, Runner};

let agent = Agent::builder("Support")
    .instructions("Be brief.")
    .model(model)            // Arc<dyn nexura_core::ChatModel>
    .tool(Arc::new(lookup_order())) // anything implementing nexura_core::Tool, e.g. #[tool]
    .build()?;               // eager validation (names, schema subset, collisions, ...)

let result = Runner::new().run(&agent, "Where is ORD-7?").await?;
println!("{}", result.final_output);
```

### Durable runs

```rust
use nexura_agents::{DurableConfig, Runner, SqliteCheckpointStore};

let store = Arc::new(SqliteCheckpointStore::open("runs.db").await?);      // checkpoints + journal + claims
let runner = Runner::builder().checkpoint_store(store.clone()).lease_ttl(Duration::from_secs(30)).build()?;
let r = runner.run_durable(&agent, "charge the order", DurableConfig::new("order-42", store.clone())).await?;

// after a crash, in any process that opens the same file:
let r = runner.recover(&agent, "order-42").await?;           // Completed, or Paused with effect_unknown
// resolve a call whose outcome is unknown after the crash:
let r = runner.resume(&agent, &interruption, Decisions::new().outcome("call-1", ResolvedOutcome::confirmed("charged #42"))).await?;
```

### Memory

```rust
let memory = Memory::builder(Arc::new(SqliteMemoryStore::open("memory.db").await?))
    .scope_fn(|ctx| Ok(MemoryScope::User(ctx.deps::<Deps>().unwrap().user_id.clone())))
    .build()?;
let agent = Agent::builder("Support").model(model).memory(memory).build()?;
```

Runnable offline examples (a scripted fake model, no keys):

* `cargo run -p nexura-agents --example quickstart`: reply, tool call, handoff, streaming.
* `cargo run -p nexura-agents --example approval`: pause, JSON round trip, digest-bound resume.

## What is implemented

| Area | Notes |
|---|---|
| `Agent` / `AgentBuilder` | instructions (static or `Fn(&RunContext)`), model, tools, handoffs, JSON-schema output (`output_schema`, typed `output::<T>(schema)`), `output_retries`, `ModelSettings`, input/output guardrails, output validators, hooks, `tool_use_behavior` (`RunLlmAgain`, `StopOnFirstTool`, `StopAtTools`), `ask_user`, `max_turns`/`max_tool_calls`/`max_handoffs`/`timeout`, `prepare_tools`, history processors, `clone_with`, `as_tool`, `definition_digest` |
| `Runner` | `run`, `run_with`, `run_streamed`, `resume`, `resume_with`, `resume_streamed`; event ordering contract of spec 1.4/5; request assembly; streaming through `ToolCallAssembler` with `text_delta` / `tool_call_delta` / `partial_output`; final-answer detection; structured-output retry feedback with the Python messages; parallel tool batches with live custom events and results committed in call order; per-tool timeout (`tell_model`/`fail`), `ToolRetry` (pure/idempotent tools only), `ModelRetry`, invalid-argument feedback, per-run tool cache; handoffs (first wins, `agent_path`, `input_filter`, typed input, `on_handoff`); `UsageLimits`; cancellation via `ExecutionContext.cancel`; overall timeout; dropping the stream cancels the run |
| Usage | `Usage::add` semantics (no fabricated zeros, `is_complete`), `usage`, `usage_by_agent`, `usage_by_model`, nested sub-agent usage via `RunContext::add_usage`, budget admit/settle through `ExecutionContext.budget` |
| `RunContext` | shared JSON `state` (persisted in sessions and interruptions), metadata, deps (`ctx.deps::<T>()`), tags, `emit` custom events, idempotency key `nx-<32 hex>`, frozen `ToolInfo` |
| Approvals | `requires_approval` (flag or rule closure), hook votes, `PolicyRules`; `RunInterruption` (schema_version 1 JSON, action/decision digests via `canonical_digest`, `pending_digests`, expiry, HMAC-SHA256 signature with constant-time verify); `Decisions { approve (digest map / `ApproveWith` edits / all / ids), reject, answers }`; checks: expired, bad signature, stored-envelope mismatch, digest mismatch, unknown / duplicate / missing decisions, edits validated against the tool schema and the transcript rewritten, single-use via `ApprovalStore`, questions for `ask_user` |
| Guardrails & hooks | `Guardrail` trait (+ `guardrail_fn` / `guardrail_sync`; `chunk_safe` / `no_passthrough` markers), input / output / tool input / tool output stages, tripwire / rewrite / reject, redacted `guardrail_decision` and `guardrail_tripped` events (`stream_guard`, `shown`), `Hooks` trait with the 12 default no-op methods and `ComposedHooks` ordering rules (flattening, one object once by data pointer) |
| Hook inheritance | Hooks of the run in progress are active for runs started inside it (`Agent::as_tool`, team members, a team used as a tool): the order is inherited hooks, the process default (`set_default_hooks(hooks, locked)`, `default_hooks()`, `RunnerBuilder::default_hooks(false)` for tests; a locked default cannot be replaced, removed or opted out), the runner's own hooks, then the agent's own (agent-level hooks are not inherited). `Runner::effective_hooks()`, `hooks::active_hooks()` / `scoped()`. Implemented with a tokio task-local, so it follows the run's task (tool futures, `join_all`, team members) but not `tokio::spawn`: wrap spawned work in `hooks::scoped(hooks::active_hooks(), ..)` |
| Stream guard | `AgentBuilder::stream_guard(StreamGuardMode | StreamGuard)`: `auto` (hold, or chunk when every output guardrail is `chunk_safe`), `hold`, `chunked` (windows of `chunk_chars`, `overlap_chars` held back and re-checked raw, `max_windows`, shown deltas carry `checked: true`, the rest is shown after the final check, a final check that contradicts shown text fails closed with a `stream_guard` tripwire) and `passthrough` (only for the agent's own guardrails; a hook's guardrails always hold, a `no_passthrough` guardrail refuses it; a guardrail that appears after text streamed fails closed). `guardrail_tripped.stream_guard` / `.shown` report the turn's mode and whether text reached the consumer. Offsets are characters; `visible_length` uses NFKC and Unicode categories |
| Built-in guardrails | PII (`secret card aadhaar pan email upi ifsc phone ipv4`, Luhn / Verhoeff, `detect_pii`, `redact_pii`, `block_pii`, `redact_output_pii`), `no_prompt_injection`, `max_length`, `allowed_topics` (also banned terms), `json_output_only` |
| Sessions | `SessionStore` (compare-and-swap on revision, `SessionConflict`, tombstones continue the revision count), `InMemorySessionStore`, `JsonFileSessionStore` (atomic replace, ids hex-encoded), versioned session JSON, `fork_session`, `pop_last_turn` |
| History | `keep_last_turns`, `fit_token_budget` (+ offline token estimator), validation that tool calls stay paired with their results, `summarize_older_turns` (rolling model summary of old turns, SHA-256-chained per-processor cache, prefix extension, `OnSummaryError::{Trim, Raise}`) and `compact_context` (budget-triggered compaction that removes whole tool exchanges, pins system messages / the latest turn / unanswered calls, optional summary model through the run budget, summaries cached per run and stored in `RunInterruption.compaction_summaries`, a new summary is re-checkpointed before the main request, `nexura.context_compacted` custom event) |
| Context selection | `ContextPolicy` (opt-in, `max_context_tokens`, `short_context_threshold_tokens`, `overflow_strategy`, eight `protect_*` flags, `json_projections`, `max_table_rows`, `max_log_lines`), `ContextSelector::{select, select_messages}` -> `ContextBundle { messages, tools, decision_record, total_tokens, is_reduced, capacity_limit, remaining_tokens }`, `ContextDecisionRecord` / `ContextItemRecord` (per-item decision, reason, protection reasons, token estimates, secret-scrubbed 200-character previews, `to_dict()` with the Python keys), `inspect_item_invariants`, `project_json`, `compact_table`, `bound_logs`, `HeuristicTokenEstimator` (Python's estimator). Applied before every model call with `AgentBuilder::context_policy` / `context_selector` or `RunnerBuilder::context_policy` (the agent's own policy wins); the decision is emitted as a `custom` run event named `context_decision` |
| Teams | `SequentialAgent`, `ParallelAgent` (fan-out, `max_concurrency`, `combine`, first failure cancels siblings), `LoopAgent` (`until`, `feedback`, 1..=100 iterations), `GroupChat` (round-robin / function / manager `SpeakerSelection`, bounded history, hard cap), the termination algebra (`MaxTurns`, `TextMention`, `termination_fn`, `\|` and `&` or `.or()` / `.and()`, Python reason strings), `RouterAgent` (function or manager agent), `Supervisor` (manager picks the next member until `FINISH` or `max_turns`). Whole-team `timeout`, cancellation (`Cancelled`, nothing raised) and `UsageLimits` over the running total. A pause inside any member yields `TeamInterruption` (prompt, finished outputs + usage, paused `RunInterruption`s; JSON round trip; HMAC-signed with the runner's secret and/or saved in its approval store, single use) and `team.resume(&interruption, Decisions)` with decisions keyed `path:call_id`: finished members are not run again, the team may pause again, `LoopAgent` keeps counting, `GroupChat` keeps the saved speakers. `run_collect` / `stream` keep the team events (and tagged member events) when a member fails; `as_tool` exposes a team to an agent. **Nested teams**: a member is a `Member` (`Agent` or any team; `Member::from(team)`, `Team::with_members(..)`), a nested team without its own `runner(..)` uses its parent's (limits cover the tree, one shared deadline), step paths are `1/0`, `TeamStep.nested` holds the nested `TeamResult`, a pause anywhere yields one signed top-level `TeamInterruption` (paused agents under their full path, `nested_prompts` for the paused nested teams) resumed with `1/0:call_id` decisions; `to_mermaid(include_tools)` on every team (nested subgraphs) and `Agent::to_mermaid`, with the label / id / class conventions of `nexura-tools::diagrams` (see `diagrams`). |
| Seams | `CheckpointStore` (called at `model_next`, `tools_pending`, `paused`, `completed`; deleted on completion/failure), `ApprovalStore`, in-memory implementations. Every new `CheckpointStore` method has a default, so older implementations keep working (they are just not journal-capable) |
| Durable runs | `PostgresCheckpointStore` / `PostgresExecutionStore` (sqlx runtime queries built by the pure `durable::postgres_sql` functions; run row `FOR UPDATE`, lease clock from `clock_timestamp()` read after the lock, fenced updates, atomic checkpoint claims, advisory lock around the schema setup, URLs never in errors), v1 SQLite checkpoint files migrated to v2 on open, `ExecutionKind::Workflow` / `parent_run_id` stored and validated by every store, `SqliteCheckpointStore` (checkpoint envelope `{schema_version, phase, interruption, ...}`, run claims, approvals, `nexura_meta.checkpoint_schema = 2`), `SqliteExecutionStore` + `InMemoryExecutionStore` (`ExecutionStore`: runs, steps, effects, events, fenced `commit`, `claim` / `renew` / `release`, `resolve_effect`, `list_recoverable` by the store clock), embedded migrations through the `nexura_exec_migrations` ledger (newer versions refused), WAL + `synchronous=FULL` + `BEGIN IMMEDIATE`, file mode 0600, `InMemoryCheckpointStore::durable()`. Leases carry fencing tokens (`u64`, bumped on every acquisition after expiry); owners are `nx1.<host>.<pid>.<start>.<uuid>` and a dead same-host owner is detected (`lease_owner_is_dead`). The runner heartbeats every `lease_ttl / 3` (a tokio task that dies with the run future) and a worker that loses its lease stops without writing (`is_lease_lost`, `is_checkpoint_lease_lost`) |
| Run budgets | `RunnerBuilder::run_budget(Arc<dyn RunBudget>)`: model and tool admissions go through it (combined with `RunConfig.exec.budget`), reservations are linked to the step they were made for (`DispatchFrame`, `dispatch_scope`, recorded in the reservation metadata), the journal state records `budget_scope`; `recover` settles the reservations a dead owner left open *before any step runs* (dispatched / maybe dispatched steps: committed as unknown usage at the estimate; a step that writes an intent first and has none: released), a run's end sweeps its own (fenced by the lease token, never fails the run), `resume` / `recover` of a scoped run without a budget is refused before anything is written and a different scope is reported (`budget_scope_changed`). Pure `decide_reservation`, `reservations_of_run`, `settle_run_reservations`; `InMemoryRunBudget` is a complete in-process `RunBudget` |
| Journal | `AgentJournal` (also: `approval_claim`, `hook_gates`, `guard_verdicts` in the run state): step intent + pending effect committed *before* a non-pure tool starts (step key `turn:<n>/call:<id>[#attempt]`, idempotency key `nx-` + 32 hex of `sha256(["<workspace>","<run>","<step key>",0])`, exposed as `ctx.idempotency_key` and, for plain `nexura_core::Tool`s, as `exec.metadata["idempotency_key"]`); outcome committed after the result is in the `tools_pending` checkpoint; `pause` releases the lease and the claim; `finish` writes the journal status before the checkpoint is deleted |
| Recovery | `Runner::run_durable(agent, input, DurableConfig { run_id, store, lease_ttl })`, `Runner::recover(agent, run_id)` / `recover_with(.., RecoverOptions { on_uncertain, .. })`: completed model turns are not requested again; `pure` / `idempotent` calls re-run with the same key; `reconcilable` calls ask `RunTool::reconcile` / `AgentTool::reconciler` (`Applied` / `NotApplied` / `Unknown`); `non_idempotent` calls pause with `RunInterruption.reason = "outcome_unknown_after_crash"` (`pause_reason() == "effect_unknown"`); `OnUncertain::{Pause, Fail, TellModel}`; a re-declared tool can only make recovery stricter; `Decisions::outcome(id, ResolvedOutcome::{confirmed, not_applied, failed})` (approve = send again, reject = tell the model) is recorded on the effect; `completed` checkpoints are replayed without a model call or second session save; a stale `paused` checkpoint is returned again |
| Approval claims, hook gates, verdicts | A journaled `resume` records its decisions (`{approval_id, turn, expires_at, approve: {id: {digest, arguments}}, reject, answers, outcomes, actor}`) in the journal state *before* the approval is consumed; intents of approved calls carry the approval id (`consumed_approvals`). A crash between claim and dispatch loses nothing and replays nothing: `recover` continues with the recorded decisions (a rejection or answer holds, an approved call runs under that approval, a never-dispatched gated call is asked again with `effect_not_applied` once the claim expired), or, when the stopped resume never consumed it, replays the claim (expired: a fresh interruption for the same calls). A second `resume` of a claimed approval is refused ("continue the run with recover()"); a refused consume restores the earlier claim and re-pauses. Calls gated by a *hook* are recorded (`turn:<n>/call:<id>`) so a recovery or resume without that hook still asks a person. `definition_digest` changes between crash and recovery / resume emit a `custom` event `definition_changed` and continue. `verdict_journal`: `verdict_key` / `verdict_identity`, `RunVerdicts` (on `RunContext::verdicts()`), `record_verdict` / `recorded_verdict`, `emit_decision`, and `journaled_guardrail(inner, JournalSpec)` which commits a guardrail's verdict before the run acts on it and reuses it (reported as `cached`) after a resume or recovery |
| Memory | `MemoryStore` (`add` / `search` / `delete` / `list` / `prune` by `MemoryScope::{User, Agent, Session}`, isolated), `InMemoryMemoryStore`, `SqliteMemoryStore`, keyword search or cosine search with a `nexura_core::EmbeddingModel`; `Memory` on `AgentBuilder::memory`: recall once per run into a block appended to each request's system message (never stored in the transcript/session, persisted in `RunInterruption.memory_block` and checkpoints so resume / recovery do not recall again, skipped for attachment-only prompts, embedding usage counted), `remember` / `recall` tools, `MemoryExtractor` hook after completed runs, sanitizing of stored text |
| Sessions | adds `SqliteSessionStore` (compare-and-swap inside `BEGIN IMMEDIATE`, tombstones, WAL) |

Differences from the Python SDK worth knowing:

* Context selection is applied by the runner (core's `GenerationRequest` has no `context_policy` field; Python applies
  it inside `BaseProvider.generate/stream`), after history processors and the memory block. `bundle.messages` is returned
  in transcript order (Python lists protected items first) and the disabled / short-context bypass returns every
  message including system prompts (Python's bypass would drop `system_prompt` items). Packing of unprotected items is
  oldest-first as in Python, so the newest plain turn is the first to be dropped: keep user messages protected (e.g.
  `required_evidence`) or raise the capacity when that matters. The runner fails with a validation error when selection
  leaves no non-system message or splits a tool call from its result, and on protected overflow (after emitting the
  record). `ContextError` converts to `NexuraError::Validation` because core has no dedicated variant.
* `summarize_older_turns` / `compact_context` live in `history` (as in Python) and take `Arc<dyn ChatModel>` plus an
  options struct; their cache keys use `canonical_digest` instead of Python's JSON dump, so digests differ from Python's.
  A summary usage is folded into the run right after the processors when a compaction summary was created, otherwise
  after the model call.

* Unknown-tool handling defaults to the Python behaviour (the whole batch fails with
  `UnknownTool` before anything runs). `Runner::builder().unknown_tools(UnknownToolPolicy::TellModel)`
  feeds an error tool result back instead.
* `max_retries` for invalid arguments / `ModelRetry` defaults to 1 per tool and run (Python `SchemaTool`
  default); configure with `AgentTool::max_retries`.
* Plain `nexura_core::Tool`s see a *snapshot* of the run state (`ToolContext.state`). Implement
  `RunTool` (context-aware) when a tool must write state, emit events, read deps or report usage.
* `RunResult` is not generic: `output` is a `serde_json::Value` and `output_as::<T>()` deserializes it.
* `expires_at` is quantized to milliseconds so signed envelopes survive JSON round trips exactly;
  the crate enables `serde_json`'s `float_roundtrip` for the same reason.
* Checkpoint payloads are now the spec envelope (`{"schema_version":1,"phase","interruption":"<json>",...}`, also for
  `paused`) instead of the earlier ad-hoc snapshot; custom `CheckpointStore`s that only store and return the value are unaffected.
* The idempotency key is now `nx-` + 32 hex of the spec's effect id (`sha256(["<workspace>","<run>","<step key>",0])`) instead of
  a hash of `run|call|tool`; it is stable across crash re-runs and differs per attempt.
* `Decisions` gained the public field `outcomes` (build with `Decisions::new().outcome(..)`).
* Lease-lost errors are `NexuraError::Conflict` with a stable prefix; test them with `durable::is_lease_lost` /
  `is_checkpoint_lease_lost` / `is_any_lease_lost` (core has no dedicated variants).
* `JsonFileSessionStore` serializes writers with an in-process mutex plus an exclusive-create lock file
  per directory (stale after 30 s); this is a best-effort guard for local disks, not for network file systems.
* Team `run` returns `Err` when a member fails, so a failed team has no `TeamResult.events`; the events are kept by
  `run_collect` (`TeamRunOutcome { result, events }`) and `stream` (events, then the error). `TeamResult.events` holds
  team-level events only; member events go to `stream`, tagged with `team`, `member`, `member_path`.
* Teams hold `Member`s: agents or other teams (`SequentialAgent::with_members` and friends; `new(Vec<Agent>)` is unchanged),
  team paths are `0`, `iter-N`, `turn-N:Name`, `select-N` joined with `/` through nested teams (`1/0`), and
  `ParallelAgent` output keys follow declaration order (serde_json `preserve_order`).
* The definition-changed warning is a `custom` run event (Rust has no warnings channel).
* The checkpoint *table* schema (`nexura_meta.checkpoint_schema`) went 1 -> 2 (workspace ids) like Python's: a version 1
  SQLite file is migrated on open, its rows going to workspace `default` (a missing `lease_seconds` becomes 30 s). The
  checkpoint *envelope* (`schema_version` 1) did not change in Python, so `decode_checkpoint` still reads version 1 only.
* `finish_run` re-reads the output guardrails (including a hook's) when the answer is final, like the Python `_finish_run`.

## Verified vs not

Verified by `cargo test -p nexura-agents` (no network; a private scripted model implements `ChatModel`):
event order and payload keys, usage accumulation, usage limits, parallel ordering with live events,
timeouts, retries, caching, max turns / tool calls / handoffs, structured-output retry feedback,
native vs prompt schema, handoff path and filters, streaming deltas, cancellation (before start, in a
model call, in a tool, while a guardrail runs), approval pause and resume (digests, tamper, signature,
expiry, replay, edits, questions, handoff targets, sessions), guardrails and policy, hooks ordering,
sessions (CAS, tombstones, file store reopen, SQLite store with two instances on one file), teams, plus the
durable / memory suites in `tests/durable.rs`, `tests/durable_store.rs`, `tests/memory_sqlite.rs` and unit tests:
crash simulation by dropping the runner future mid-tool and recovering with a new `Runner` / store on the same SQLite
file, idempotency key stability across re-runs and a new key after `not_applied`, takeover after the TTL and
fencing of the old owner (journal commit/renew/release and checkpoint save/delete), the heartbeat keeping a lease alive
through a tool longer than the TTL, effect-unknown pause and every outcome resolution, reconcile paths,
`on_uncertain` policies, replay of a lost cleanup, journaled approval pause / resume, the store contract on both
backends (immutability, effect state machine, store-clock expiry, concurrent claims, migrations ledger, file mode, WAL),
memory recall once across pause/resume and crash recovery, scope isolation, embedding and SQLite search, extraction.
Nested teams by `tests/teams_nested.rs` (full paths, pause / resume through the top team including repeated pauses, loops, routers, supervisors and group chats with nested teams, signed `nested_prompts`, runner inheritance, timeout / cancellation, failure events, Mermaid output). Run budgets by the `run_budget` unit tests (every settlement branch, fencing, idempotence) and `tests/run_budget.rs` (scope recorded, linkage, crash -> takeover settlement, terminal sweep, fail-closed resume / recover). The Postgres stores by pure unit tests of the query builders and by `#[ignore]` live tests in `tests/durable_store.rs` (`NEXURA_TEST_POSTGRES_URL`; the same journal contract as SQLite, concurrent claims and schema setup, the checkpoint fence, approvals, a crash and recovery across two pools). Teams are verified by `tests/teams_full.rs` (parallel / loop / group chat behaviour, the termination algebra with the Python reason strings, signed envelopes: tampered prompt, wrong secret, expiry, JSON round trip, single use through an approval store, decision checks, resume across several pauses, events on failure, streams, whole-team timeout, cancellation, team usage limits, `as_tool` with hook inheritance). The stream guard by `tests/stream_guard.rs` and the `stream_guard` unit tests (modes, window hold-back, rewrites that reach into the held tail, conflict, `max_windows`, non-ASCII offsets, interim text before tool calls). Hook inheritance by `tests/hooks_inherit.rs` (own process: it touches the process default). Approval claims, hook gates, the definition warning and verdict reuse by `tests/durable_claims.rs` (crash between claim and dispatch, recovery without the hook, refused consume, claim replay and expiry, a recovered run not re-judging). Context selection is verified by `src/context/*` unit tests (protection regexes, projections, table / log bounding, packing, overflow, scoping, previews, estimator) and `tests/context_selection.rs` (engine integration, events, overflow failure, runner default vs agent policy, both history processors, summary reuse through `RunInterruption`). Not verified: the crash-recovery path of `compact_context` summaries end to end (the re-checkpoint before the main request is implemented but only the processor-level reuse and the interruption round trip are tested), and numeric parity with Python beyond the ported invariants.
Not verified: the Postgres stores against anything but Postgres 16 and a single database host; a budget ledger shared by several processes (only the in-process `InMemoryRunBudget` exists); stream-guard window arithmetic against Python on non-Latin scripts beyond the NFKC / category rules ported (Python and Rust Unicode tables may differ by version); concurrent `resume` of one approval from two processes (the journal claim and the approval store make it single use, but only one process is simulated); lease behaviour across real processes (tests use one process and drop futures), handoff
restoration after a crash between a handoff call and its application, parallel tool batches mid-crash, SQLite on
network file systems. Not verified: behaviour against real providers
(none are called), cross-language digest equality beyond the documented canonical JSON vectors.

## Not implemented yet (known gaps)

* A pre-claim run (resumed before approval claims existed) keeps the old rule: its gated calls without a journaled
  dispatch are asked again.
* Run budgets: only [`run_budget::InMemoryRunBudget`] ships here (a persistent ledger over SQLite / Postgres implements
  the `RunBudget` trait; core's plain `Budget` cannot be swept and keeps working next to it). Reservations are linked to
  steps through a tokio task-local (work moved to a `tokio::spawn`ed task loses the link; wrap it with
  `run_budget::with_dispatch_path`). The `custom` event `budget_settlement_skipped` replaces Python's warning when the
  lease cannot be confirmed for the terminal sweep (that sweep is then left to the next takeover; Python re-tries it after
  the terminal commit). A run recovered from a checkpoint written before it had a journal row does not record its budget
  scope. Cancelled runs are not swept (they keep their checkpoint and are recovered later).
* `recover` needs a journal-capable store (a store without a journal cannot prove which calls ran) and an `Agent`
  argument (`recover(&agent, run_id)`), because tools and handoffs are code.
* Durable runs are not streamed (`run_durable` / `recover` return the collected `RunResult`).
* Memory: `dedupe_threshold` near-duplicate consolidation (only exact normalized-text dedupe), per-memory TTL on stores
  other than through `Memory::builder().ttl`, and `Memory` adds nothing to `definition_digest` beyond its tools.
* MCP, A2A, skills, prompts, tracing, evals.
* Stream guard: no built-in guardrail is marked `chunk_safe` / `no_passthrough` (a policy crate sets the markers); no
  tracing events for the stream guard.
* Hook inheritance: Python's `requires_model_stages` refusal for callers that run models without the hooks' model stages
  (`AgentCoordinator`, MCP serving) is not ported (no such callers in this crate); `set_default_hooks` takes one hooks
  object (compose several with `ComposedHooks`); hooks are not copied into `tokio::spawn`ed tasks.
* Tool files / attachments returned by tools; `Harness` (skills, todo, filesystem tools).
* `RunBudget` turn and tool-call limits (`record_turn` / `record_tool_call`), pricing and cost limits: the shipped
  `InMemoryRunBudget` has a token allowance only.
* Scoped tools (`approval_scope`); an interruption carrying `tool_scopes` is refused on resume.
* Context selection: the Python selector has no output reserve, keep-recent rule, tool-result truncation or pinned-message
  concept, so none exists here; `OverflowStrategy::TruncateUnprotected` behaves like `Fail` (as in Python); Python's
  `UnauthorizedSourceError` / `ProtectedInvariantViolationError` are never raised by the selector and are not defined;
  `ProviderMessage` parts do not exist (core `Message` is the only message type); `ContextItem.content` previews and
  token estimates of dict / list content use Python `repr` text but a message with no text is rendered as its JSON.
* Unicode NFKC normalization in the
  PII / injection pre-filters; `SequentialAgent` handoff of attachments.
* Teams: a `TeamInterruption` for runs that were cancelled (a cancelled team cannot be resumed, as in Python). A
  nested team's step result is a summary `RunResult` (`TeamStep.nested` holds the `TeamResult`), so `until`, `handoff`,
  `feedback` and `combine` closures see output, usage and status of a nested team but no transcript. A router or
  supervisor with a nested team names it in the path (`0:<name>`, `turn-1:<name>`), so member names of those teams and of
  group chats cannot contain `/`.
* Verdict journaling is a toolkit (`verdict_journal`, `journaled_guardrail`); the policy engine that calls it (model-based
  rules, policy digests) lives in the guardrails crate.
* Python's `Agent.override` and the sync `run` wrappers.
* Postgres: a persistent *usage ledger* (budget reservations) and the Python `nexura-runtime` run / approval / session
  tables; only the execution journal, checkpoints, claims and approvals have a Postgres store.
