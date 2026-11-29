//! The agent loop: [`Runner`] drives an [`Agent`] through model turns, tool calls, handoffs,
//! guardrails, approvals and sessions, emitting an ordered stream of [`RunEvent`]s.

mod budget;
mod engine;
mod recover;
mod resume;
mod tools;

pub(crate) use engine::redact;

/// The Python-style error class name of an error (used in `*_failed` events).
pub(crate) fn error_type_name(e: &NexuraError) -> &'static str {
    engine::error_type(e)
}

use std::any::Any;
use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use futures::stream::BoxStream;
use futures::Future;
use nexura_core::{Attachment, ExecutionContext, Message, NexuraError, Result, Usage};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::agent::Agent;
use crate::checkpoint::{ApprovalStore, CheckpointStore};
use crate::durable::{DurableConfig, RecoverOptions, DEFAULT_LEASE_TTL};
use crate::events::RunEvent;
use crate::hooks::{ComposedHooks, DynHooks};
use crate::interruption::{Decisions, RunInterruption};
use crate::limits::{ModelSettings, UsageLimits};
use crate::session::DynSessionStore;

/// Final status of a run. `Failed` is never produced by the runner (failures are `Err`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    /// The agent produced its final answer.
    Completed,
    /// Reserved; failures are returned as `Err`.
    Failed,
    /// The cancellation token fired.
    Cancelled,
    /// Waiting for human decisions; see `RunResult::interruption`.
    Paused,
}

/// Outcome of a run.
#[derive(Debug, Clone)]
pub struct RunResult {
    /// Run id.
    pub run_id: String,
    /// Final answer text (empty unless completed).
    pub final_output: String,
    /// Transcript at the end of the run.
    pub messages: Vec<Message>,
    /// Every event of the run, in order.
    pub events: Vec<RunEvent>,
    /// Accumulated usage (`None` fields mean the provider never reported them).
    pub usage: Usage,
    /// Tool calls completed.
    pub tool_calls_count: u32,
    /// Model turns.
    pub turns_count: u32,
    /// Wall-clock duration.
    pub duration_seconds: f64,
    /// Status.
    pub status: RunStatus,
    /// Validated structured output, or the text as a JSON string.
    pub output: Value,
    /// Present when paused.
    pub interruption: Option<RunInterruption>,
    /// The agent that produced the result.
    pub last_agent: Option<Agent>,
    /// Agents that were active, in order.
    pub agent_path: Vec<String>,
    /// Final `RunContext.state`.
    pub state: Map<String, Value>,
    /// Usage per agent name.
    pub usage_by_agent: BTreeMap<String, Usage>,
    /// Usage per model label.
    pub usage_by_model: BTreeMap<String, Usage>,
    /// Run tags.
    pub tags: Vec<String>,
}

impl RunResult {
    /// Deserialize the structured output into `T`.
    pub fn output_as<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_value(self.output.clone()).map_err(|e| NexuraError::OutputValidation(format!("output does not match the requested type: {e}")))
    }

    /// Events of one type (handy in tests and UIs).
    pub fn events_of(&self, kind: crate::events::RunEventType) -> Vec<&RunEvent> {
        self.events.iter().filter(|e| e.kind == kind).collect()
    }
}

/// A piece of a multi-part prompt.
#[derive(Debug, Clone)]
pub enum InputPart {
    /// Text.
    Text(String),
    /// An attachment (image, document, audio).
    Attachment(Attachment),
}

/// What to run an agent on.
#[derive(Debug, Clone)]
pub enum Input {
    /// One user message.
    Text(String),
    /// A ready-made list of messages (appended after history/session messages).
    Messages(Vec<Message>),
    /// Text and attachments combined into one user message.
    Parts(Vec<InputPart>),
}

impl From<&str> for Input {
    fn from(s: &str) -> Self {
        Input::Text(s.to_string())
    }
}
impl From<String> for Input {
    fn from(s: String) -> Self {
        Input::Text(s)
    }
}
impl From<Vec<Message>> for Input {
    fn from(m: Vec<Message>) -> Self {
        Input::Messages(m)
    }
}
impl From<Vec<InputPart>> for Input {
    fn from(m: Vec<InputPart>) -> Self {
        Input::Parts(m)
    }
}

impl Input {
    pub(crate) fn into_messages(self) -> Vec<Message> {
        match self {
            Input::Text(t) => vec![Message::user(t)],
            Input::Messages(m) => m,
            Input::Parts(parts) => {
                let mut texts = Vec::new();
                let mut atts = Vec::new();
                for p in parts {
                    match p {
                        InputPart::Text(t) => texts.push(t),
                        InputPart::Attachment(a) => atts.push(a),
                    }
                }
                let mut m = Message::user(texts.join("\n\n"));
                if texts.is_empty() {
                    m.content = None;
                }
                m.attachments = atts;
                vec![m]
            }
        }
    }
}

/// Per-run options.
#[derive(Clone, Default)]
pub struct RunConfig {
    /// Session id (required when a session store is in effect).
    pub session_id: Option<String>,
    /// Explicit history (forbidden together with a session store).
    pub history: Option<Vec<Message>>,
    /// Overall timeout (default: the agent's).
    pub timeout: Option<Duration>,
    /// Application dependencies, read back with `RunContext::deps::<T>()`.
    pub deps: Option<Arc<dyn Any + Send + Sync>>,
    /// Cancellation token, budget and identity.
    pub exec: ExecutionContext,
    /// Initial `RunContext.state` (merged over a session's saved state).
    pub state: Map<String, Value>,
    /// Run tags (non-empty strings).
    pub tags: Vec<String>,
    /// Run metadata.
    pub metadata: Map<String, Value>,
    /// Session store for this run (overrides the runner's).
    pub session_store: Option<DynSessionStore>,
    /// Emit `text_delta` / `tool_call_delta` events by streaming from the model.
    pub stream_text: bool,
}

impl RunConfig {
    /// Run with a session.
    pub fn with_session(mut self, id: impl Into<String>) -> Self {
        self.session_id = Some(id.into());
        self
    }
    /// Provide dependencies.
    pub fn with_deps<T: Any + Send + Sync>(mut self, deps: T) -> Self {
        self.deps = Some(Arc::new(deps));
        self
    }
    /// Use a cancellation context.
    pub fn with_exec(mut self, exec: ExecutionContext) -> Self {
        self.exec = exec;
        self
    }
    /// Overall timeout.
    pub fn with_timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }
    /// Initial state key.
    pub fn with_state(mut self, key: impl Into<String>, value: Value) -> Self {
        self.state.insert(key.into(), value);
        self
    }
    /// Add a tag.
    pub fn with_tag(mut self, t: impl Into<String>) -> Self {
        self.tags.push(t.into());
        self
    }
    /// Explicit history.
    pub fn with_history(mut self, h: Vec<Message>) -> Self {
        self.history = Some(h);
        self
    }
    /// Session store for this run.
    pub fn with_session_store(mut self, s: DynSessionStore) -> Self {
        self.session_store = Some(s);
        self
    }
    /// Stream text deltas.
    pub fn streaming(mut self) -> Self {
        self.stream_text = true;
        self
    }
}

/// What to do when the model calls a tool the agent does not offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnknownToolPolicy {
    /// Fail the whole batch with `UnknownTool` (Python SDK behaviour; default).
    #[default]
    Fail,
    /// Tell the model with an error tool result and let it try again (`retry` event with
    /// reason `unknown_tool`).
    TellModel,
}

#[derive(Clone)]
pub(crate) struct RunnerCfg {
    pub session_store: Option<DynSessionStore>,
    pub hooks: Vec<DynHooks>,
    pub usage_limits: Option<UsageLimits>,
    pub model_settings: ModelSettings,
    pub max_handoffs: Option<u32>,
    pub checkpoint_store: Option<Arc<dyn CheckpointStore>>,
    pub approval_store: Option<Arc<dyn ApprovalStore>>,
    pub approval_ttl: Duration,
    pub signing_secret: Option<Vec<u8>>,
    pub unknown_tools: UnknownToolPolicy,
    pub lease_ttl: Duration,
    pub context_selector: Option<crate::context::ContextSelector>,
    pub use_default_hooks: bool,
    pub run_budget: Option<Arc<dyn crate::run_budget::RunBudget>>,
}

impl Default for RunnerCfg {
    fn default() -> Self {
        Self {
            session_store: None,
            hooks: Vec::new(),
            usage_limits: None,
            model_settings: ModelSettings::default(),
            max_handoffs: None,
            checkpoint_store: None,
            approval_store: None,
            approval_ttl: Duration::from_secs(3600),
            signing_secret: None,
            unknown_tools: UnknownToolPolicy::Fail,
            lease_ttl: DEFAULT_LEASE_TTL,
            context_selector: None,
            use_default_hooks: true,
            run_budget: None,
        }
    }
}

/// Builder for [`Runner`].
#[derive(Default)]
pub struct RunnerBuilder {
    cfg: RunnerCfg,
}

impl RunnerBuilder {
    /// Persist conversations in `store`.
    pub fn session_store(mut self, store: DynSessionStore) -> Self {
        self.cfg.session_store = Some(store);
        self
    }
    /// Add hooks (composed in call order, before the agent's own hooks).
    pub fn hooks(mut self, h: DynHooks) -> Self {
        self.cfg.hooks.push(h);
        self
    }
    /// `false` leaves the process default hooks ([`set_default_hooks`](crate::hooks::set_default_hooks))
    /// out of this runner's runs. For tests only: hooks inherited from an enclosing run still apply
    /// and a locked default makes [`build`](Self::build) fail.
    pub fn default_hooks(mut self, use_default: bool) -> Self {
        self.cfg.use_default_hooks = use_default;
        self
    }
    /// Run-wide usage limits.
    pub fn usage_limits(mut self, l: UsageLimits) -> Self {
        self.cfg.usage_limits = Some(l);
        self
    }
    /// Default context selection for every agent that has no `context_policy` of its own
    /// (see [`AgentBuilder::context_policy`](crate::AgentBuilder::context_policy)).
    pub fn context_policy(mut self, policy: crate::context::ContextPolicy) -> Self {
        self.cfg.context_selector = Some(crate::context::ContextSelector::new(policy));
        self
    }
    /// Runner-level model settings (the agent's settings override them).
    pub fn model_settings(mut self, s: ModelSettings) -> Self {
        self.cfg.model_settings = s;
        self
    }
    /// Override the starting agent's `max_handoffs`.
    pub fn max_handoffs(mut self, n: u32) -> Self {
        self.cfg.max_handoffs = Some(n);
        self
    }
    /// Checkpoint seam called at pause points.
    pub fn checkpoint_store(mut self, s: Arc<dyn CheckpointStore>) -> Self {
        self.cfg.checkpoint_store = Some(s);
        self
    }
    /// Lease length of durable runs (default 30 s); the heartbeat renews every third of it. Only
    /// used when the checkpoint store is journal-capable (e.g. `SqliteCheckpointStore`).
    pub fn lease_ttl(mut self, d: Duration) -> Self {
        self.cfg.lease_ttl = d;
        self
    }
    /// Store used to authenticate and single-use approvals.
    pub fn approval_store(mut self, s: Arc<dyn ApprovalStore>) -> Self {
        self.cfg.approval_store = Some(s);
        self
    }
    /// Lifetime of an interruption (default 1 hour).
    pub fn approval_ttl(mut self, d: Duration) -> Self {
        self.cfg.approval_ttl = d;
        self
    }
    /// HMAC-SHA256 secret used to sign interruptions and verify them on resume.
    pub fn approval_signing_secret(mut self, secret: impl Into<Vec<u8>>) -> Self {
        self.cfg.signing_secret = Some(secret.into());
        self
    }
    /// A run-scoped budget (see [`run_budget`](crate::run_budget)): every model and tool call is
    /// admitted by it, its reservations are linked to the run step they were made for, and the
    /// reservations a dead owner left open are settled when the run is taken over
    /// (`recover`) and when a run ends. A run started under it records its scope and can only be
    /// continued (`resume`, `recover`) by a runner that has a run budget. Works together with an
    /// `ExecutionContext.budget` in `RunConfig::exec` (a call must be admitted by both).
    pub fn run_budget(mut self, budget: Arc<dyn crate::run_budget::RunBudget>) -> Self {
        self.cfg.run_budget = Some(budget);
        self
    }
    /// Behaviour for tool calls that name a tool the agent does not offer.
    pub fn unknown_tools(mut self, p: UnknownToolPolicy) -> Self {
        self.cfg.unknown_tools = p;
        self
    }
    /// Validate and build.
    pub fn build(self) -> Result<Runner> {
        let c = &self.cfg;
        if c.approval_ttl.is_zero() {
            return Err(NexuraError::Validation("approval_ttl must be positive.".into()));
        }
        if c.lease_ttl.is_zero() {
            return Err(NexuraError::Validation("lease_ttl must be positive.".into()));
        }
        if c.signing_secret.as_ref().is_some_and(Vec::is_empty) {
            return Err(NexuraError::Validation("approval_signing_secret must not be empty.".into()));
        }
        c.model_settings.validate()?;
        if !c.use_default_hooks && crate::hooks::default_hooks_locked() {
            return Err(NexuraError::Validation("default_hooks(false) is not allowed: the default hooks are locked by the operator (set_default_hooks(.., locked = true)).".into()));
        }
        Ok(Runner { inner: Arc::new(self.cfg) })
    }
}

/// Executes agents. Cheap to clone; one runner can serve many concurrent runs.
#[derive(Clone, Default)]
pub struct Runner {
    pub(crate) inner: Arc<RunnerCfg>,
}

pub(crate) enum Start {
    Fresh(Input),
    Resume { interruption: Box<RunInterruption>, decisions: Decisions },
    Durable { input: Input, durable: DurableConfig },
    Recover { run_id: String, opts: Box<RecoverOptions> },
}

impl Runner {
    /// A runner with defaults (no store, no hooks, no limits).
    pub fn new() -> Self {
        Self::default()
    }

    /// Start configuring a runner.
    pub fn builder() -> RunnerBuilder {
        RunnerBuilder::default()
    }

    /// The hooks a run started now would use, before the agent's own hooks: the hooks inherited
    /// from an enclosing run (this task), the process default ([`set_default_hooks`](crate::hooks::set_default_hooks);
    /// left out with `RunnerBuilder::default_hooks(false)` unless locked), then this runner's own
    /// hooks; each object once. Agent-level hooks are not inherited by nested runs.
    pub fn effective_hooks(&self) -> ComposedHooks {
        crate::hooks::effective_hooks(&self.inner.hooks, self.inner.use_default_hooks)
    }

    pub(crate) fn composed_hooks(&self, agent: &Agent) -> ComposedHooks {
        let mut hs: Vec<DynHooks> = self.effective_hooks().members().to_vec();
        hs.extend(agent.cfg().hooks.iter().cloned());
        ComposedHooks::new(hs)
    }

    /// Hooks that runs started inside this run inherit.
    fn scope_hooks(&self) -> Vec<DynHooks> {
        self.effective_hooks().members().to_vec()
    }

    /// Run `agent` on `input` to completion.
    pub async fn run(&self, agent: &Agent, input: impl Into<Input>) -> Result<RunResult> {
        self.run_with(agent, input, RunConfig::default()).await
    }

    /// Run with per-run options.
    pub async fn run_with(&self, agent: &Agent, input: impl Into<Input>, cfg: RunConfig) -> Result<RunResult> {
        self.collect(agent, Start::Fresh(input.into()), cfg).await
    }

    /// Stream the run's events (text deltas are included). A failing run yields `run_failed`
    /// and then `Err(error)`; dropping the stream cancels the run.
    pub fn run_streamed(&self, agent: &Agent, input: impl Into<Input>) -> BoxStream<'static, Result<RunEvent>> {
        self.run_streamed_with(agent, input, RunConfig { stream_text: true, ..Default::default() })
    }

    /// Stream with per-run options (`stream_text` is honoured as given).
    pub fn run_streamed_with(&self, agent: &Agent, input: impl Into<Input>, cfg: RunConfig) -> BoxStream<'static, Result<RunEvent>> {
        self.stream(agent, Start::Fresh(input.into()), cfg)
    }

    /// Continue a paused run with reviewer decisions. See the spec (section 5.8) for the
    /// checks: expiry, signature/store authentication, digest binding, exactly one decision
    /// per pending call, edited arguments validated, replay refused.
    pub async fn resume(&self, agent: &Agent, interruption: &RunInterruption, decisions: Decisions) -> Result<RunResult> {
        self.resume_with(agent, interruption, decisions, RunConfig::default()).await
    }

    /// Resume with per-run options (deps, cancel, timeout, session store).
    pub async fn resume_with(&self, agent: &Agent, interruption: &RunInterruption, decisions: Decisions, cfg: RunConfig) -> Result<RunResult> {
        self.collect(agent, Start::Resume { interruption: Box::new(interruption.clone()), decisions }, cfg).await
    }

    /// Resume and stream events.
    pub fn resume_streamed(&self, agent: &Agent, interruption: &RunInterruption, decisions: Decisions, cfg: RunConfig) -> BoxStream<'static, Result<RunEvent>> {
        self.stream(agent, Start::Resume { interruption: Box::new(interruption.clone()), decisions }, cfg)
    }

    /// Run `agent` durably: the run gets the caller-chosen `durable.run_id`, is leased (with a
    /// heartbeat every `lease_ttl / 3`), checkpointed and journaled in `durable.store`, and can be
    /// continued with [`recover`](Self::recover) if the process dies. Fails when the store is not
    /// journal-capable or the run id already exists.
    pub async fn run_durable(&self, agent: &Agent, input: impl Into<Input>, durable: DurableConfig) -> Result<RunResult> {
        self.run_durable_with(agent, input, durable, RunConfig::default()).await
    }

    /// [`run_durable`](Self::run_durable) with per-run options.
    pub async fn run_durable_with(&self, agent: &Agent, input: impl Into<Input>, durable: DurableConfig, cfg: RunConfig) -> Result<RunResult> {
        self.collect(agent, Start::Durable { input: input.into(), durable }, cfg).await
    }

    /// Continue a run after a crash from its last checkpoint, using the runner's checkpoint
    /// store (see [`RunnerBuilder::checkpoint_store`]) and [`RecoverOptions::default`].
    ///
    /// Completed model turns are not requested again. Tool calls without a recorded result are
    /// settled by their effect class: `pure` / `idempotent` calls run again with the *same*
    /// idempotency key; `reconcilable` calls ask the tool's reconcile hook (`Applied` answers the
    /// call, `NotApplied` runs it, `Unknown` is in doubt); `non_idempotent` calls are in doubt
    /// and, by default, pause the run with `RunInterruption.reason ==
    /// "outcome_unknown_after_crash"` until [`Decisions::outcome`] resolves them. A run whose
    /// journal lease is still held by a live worker is refused; wait for the lease to expire
    /// (or for a dead same-host owner to be detected).
    pub async fn recover(&self, agent: &Agent, run_id: &str) -> Result<RunResult> {
        self.recover_with(agent, run_id, RecoverOptions::default()).await
    }

    /// [`recover`](Self::recover) with options (policy for uncertain calls, deps, timeout, store).
    pub async fn recover_with(&self, agent: &Agent, run_id: &str, opts: RecoverOptions) -> Result<RunResult> {
        let cfg = opts.config.clone();
        self.collect(agent, Start::Recover { run_id: run_id.to_string(), opts: Box::new(opts) }, cfg).await
    }

    /// Drive a run whose events go to `tx` as they happen (teams forward them tagged).
    pub(crate) async fn drive_into(&self, agent: &Agent, start: Start, cfg: RunConfig, tx: mpsc::UnboundedSender<RunEvent>) -> Result<RunResult> {
        crate::hooks::scope_future(self.scope_hooks(), engine::drive(self.clone(), agent.clone(), start, cfg, tx)).await
    }

    async fn collect(&self, agent: &Agent, start: Start, cfg: RunConfig) -> Result<RunResult> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let res = crate::hooks::scope_future(self.scope_hooks(), engine::drive(self.clone(), agent.clone(), start, cfg, tx)).await;
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        res.map(|mut r| {
            r.events = events;
            r
        })
    }

    fn stream(&self, agent: &Agent, start: Start, cfg: RunConfig) -> BoxStream<'static, Result<RunEvent>> {
        let (tx, mut rx) = mpsc::unbounded_channel::<RunEvent>();
        let mut fut: Pin<Box<dyn Future<Output = Result<RunResult>> + Send>> =
            Box::pin(crate::hooks::scope_future(self.scope_hooks(), engine::drive(self.clone(), agent.clone(), start, cfg, tx)));
        let mut outcome: Option<Result<()>> = None;
        let mut fut_done = false;
        let mut done = false;
        Box::pin(futures::stream::poll_fn(move |cx| {
            loop {
                if let Poll::Ready(Some(ev)) = rx.poll_recv(cx) {
                    return Poll::Ready(Some(Ok(ev)));
                }
                if !fut_done {
                    match fut.as_mut().poll(cx) {
                        Poll::Ready(r) => {
                            fut_done = true;
                            outcome = Some(r.map(|_| ()));
                            continue;
                        }
                        Poll::Pending => return Poll::Pending,
                    }
                }
                // Engine finished: drain what is left, then surface the error once.
                return match rx.poll_recv(cx) {
                    Poll::Ready(Some(ev)) => Poll::Ready(Some(Ok(ev))),
                    _ => {
                        if done {
                            Poll::Ready(None)
                        } else {
                            done = true;
                            match outcome.take() {
                                Some(Err(e)) => Poll::Ready(Some(Err(e))),
                                _ => Poll::Ready(None),
                            }
                        }
                    }
                };
            }
        }))
    }
}
