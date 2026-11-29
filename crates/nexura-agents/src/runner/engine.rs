//! The per-run engine: state, turn loop, model call, final-answer path, guardrails, handoffs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures::StreamExt;
use nexura_core::{
    GenerationRequest, Message, ModelResponse, NexuraError, Result, Role, StreamDelta, ToolCall, ToolCallAssembler, ToolChoice, Usage,
};
use parking_lot::Mutex;
use regex::Regex;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use super::{RunConfig, RunResult, RunStatus, Runner, Start};
use crate::agent::Agent;
use crate::checkpoint::CheckpointStore;
use crate::context::{CustomEvent, RunContext};
use crate::durable::{encode_checkpoint, is_any_lease_lost, lease_lost, new_lease_owner, AgentJournal, DurableConfig, ExecutionStatus, OnUncertain};
use crate::events::{RunEvent, RunEventType};
use crate::guardrails::{decision_record, DynGuardrail, GuardValue, GuardrailResult};
use crate::handoff::Handoff;
use crate::context::{ContextError, ContextSelector, SelectScope};
use crate::history::{apply_processors, check_tool_pairs, is_retry_feedback, OUTPUT_RETRY_PREFIX, OUTPUT_RETRY_SUFFIX, VALIDATOR_RETRY_PREFIX, VALIDATOR_RETRY_SUFFIX};
use crate::hooks::{ComposedHooks, Hooks};
use crate::interruption::RunInterruption;
use crate::json_schema::validate_instance;
use crate::partial::parse_partial;
use crate::session::{message_to_value, DynSessionStore};
use crate::stream_guard::{resolve_mode, TextGate, TurnMode};
use crate::tool::{AgentTool, ToolUseBehavior};

/// Internal control flow: cancellation is not an error to the caller.
pub(super) enum Abort {
    Cancelled,
    Error(NexuraError),
}

impl From<NexuraError> for Abort {
    fn from(e: NexuraError) -> Self {
        match e {
            NexuraError::Cancelled => Abort::Cancelled,
            other => Abort::Error(other),
        }
    }
}

pub(super) type R<T> = std::result::Result<T, Abort>;

pub(super) const UNKNOWN_RESULT: &str = "The outcome of this action is unknown: the process stopped while it was running. It was not retried.";
pub(super) const FAILED_PREFIXES: &[&str] = &[
    "Tool call rejected by a human reviewer: ",
    "Retry requested by tool '",
    "Invalid arguments for '",
    "Tool call blocked by guardrail '",
    "Tool result blocked by guardrail '",
    "Tool call timed out: ",
    "Unknown tool '",
];
const WITHHELD: &str = "[reply withheld: it was not checked by the output guardrails]";

/// Human decisions applied while running a resumed batch.
#[derive(Default, Clone)]
pub(super) struct EngineDecisions {
    pub approved: HashSet<String>,
    pub rejected: HashMap<String, String>,
    pub answers: HashMap<String, String>,
    /// Calls answered without running whose journal step still needs its outcome recorded
    /// (`call id -> step key`).
    pub heal: HashMap<String, String>,
    /// The approval the human decisions belong to: intents of approved calls carry it.
    pub approval_id: Option<String>,
}

pub(super) struct ResumeBatch {
    pub calls: Vec<ToolCall>,
    pub decisions: EngineDecisions,
    /// Outcomes of in-doubt calls given with the resume (`Decisions::outcome`).
    pub outcomes: BTreeMap<String, crate::durable::ResolvedOutcome>,
    pub actor: String,
    /// The interruption was an `outcome_unknown_after_crash` pause.
    pub unknown: bool,
}

/// Outcome of one finished tool call, in call order.
pub(super) struct BatchEntry {
    pub name: String,
    pub text: String,
    pub ok: bool,
}

pub(super) enum Step {
    Continue,
    Done(Box<RunResult>),
}

pub(super) struct Engine {
    pub runner: Runner,
    pub tx: UnboundedSender<RunEvent>,
    pub cust_rx: Option<UnboundedReceiver<CustomEvent>>,
    pub run_id: String,
    pub started: Instant,
    pub deadline: Option<Instant>,
    pub effective_timeout: Option<Duration>,
    pub ctx: RunContext,
    pub messages: Vec<Message>,
    pub agent: Agent,
    pub root: Agent,
    pub hooks: ComposedHooks,
    pub path: Vec<String>,
    pub handoffs_count: u32,
    pub pending_handoff: Option<(Handoff, String, String)>,
    pub root_system: Option<Message>,
    pub turn: u32,
    pub tool_calls_count: u32,
    pub requests: u64,
    pub usage: Usage,
    pub output_attempts: u32,
    pub session_id: Option<String>,
    pub expected_revision: i64,
    pub agent_started_at: usize,
    pub usage_by_agent: BTreeMap<String, Usage>,
    pub usage_by_model: BTreeMap<String, Usage>,
    pub offered_tools: HashMap<String, AgentTool>,
    pub offered_handoffs: HashMap<String, Handoff>,
    pub model_called: bool,
    pub tool_retries: Mutex<HashMap<String, u32>>,
    pub tool_cache: Mutex<HashMap<String, String>>,
    pub session_store: Option<DynSessionStore>,
    pub stream_text: bool,
    pub unchecked: Option<usize>,
    pub batch: Vec<BatchEntry>,
    pub tags: Vec<String>,
    pub reason: Option<String>,
    pub durable: DurableState,
    /// Mode of the streamed model turn in progress (`None` when text is not streamed).
    pub turn_mode: Option<TurnMode>,
    /// Held / chunked reply text of the turn in progress.
    pub text_gate: Option<TextGate>,
    /// Whether any reply text of the turn reached the consumer.
    pub text_shown: bool,
    /// Hook approval gates of the current turn (`turn:<n>/call:<id>`), also kept in the journal.
    pub hook_gates: Mutex<HashSet<String>>,
    /// `(stored digest, current digest)` when a recovered or resumed run's agent definition changed.
    pub definition_changed: Option<(String, String)>,
}

/// Everything the engine needs to be durable: the checkpoint store, the run's journal (when the
/// store is journal-capable) and bookkeeping between a tool's intent and its outcome.
pub(super) struct DurableState {
    pub store: Option<Arc<dyn CheckpointStore>>,
    pub journal: Option<Arc<AgentJournal>>,
    /// Recalled memory block (appended to each request's system message, never stored).
    pub memory_block: String,
    /// `call id -> step key` of calls with a journaled intent awaiting their outcome.
    pub dispatched: Mutex<HashMap<String, String>>,
    /// Results of the calls of the current batch that finished before a crash.
    pub recovered_batch: Vec<BatchEntry>,
    /// A checkpoint write failed: the previous checkpoint stays the truth (no cleanup).
    pub ckpt_failed: AtomicBool,
    /// Leave checkpoint and journal untouched when the run errors (recovery refusals).
    pub keep_on_fail: bool,
    pub on_uncertain: OnUncertain,
    /// The run continues under another budget scope than it started under (`custom` event).
    pub budget_warning: Option<Value>,
}

impl DurableState {
    pub fn new(store: Option<Arc<dyn CheckpointStore>>) -> Self {
        Self {
            store,
            journal: None,
            memory_block: String::new(),
            dispatched: Mutex::new(HashMap::new()),
            recovered_batch: Vec::new(),
            ckpt_failed: AtomicBool::new(false),
            keep_on_fail: false,
            on_uncertain: OnUncertain::Pause,
            budget_warning: None,
        }
    }
}

pub(super) fn error_type(e: &NexuraError) -> &'static str {
    use NexuraError::*;
    match e {
        Validation(_) => "SDKValidationError",
        UnknownTool { .. } => "UnknownToolError",
        ToolValidation { .. } => "ToolValidationError",
        ToolExecution { .. } => "ToolExecutionError",
        ModelRetry(_) => "ModelRetry",
        Capability { .. } => "CapabilityError",
        ProviderAuth { .. } => "ProviderAuthError",
        ProviderRateLimited { quota_exceeded: true, .. } => "ProviderQuotaExceededError",
        ProviderRateLimited { .. } => "ProviderRateLimitedError",
        ProviderClient { .. } => "ProviderClientError",
        ProviderContentFilter { .. } => "ProviderContentFilterError",
        ProviderContextLength { .. } => "ProviderContextLengthError",
        ProviderServer { .. } => "ProviderServerError",
        ProviderResponse { .. } => "ProviderResponseError",
        ProviderTimeout { .. } => "ProviderTimeoutError",
        MalformedToolCallArguments { .. } => "MalformedToolCallArgumentsError",
        StreamCancelled(_) => "StreamCancelledError",
        MaxTurnsExceeded(_) => "MaxTurnsExceededError",
        MaxToolCallsExceeded(_) => "MaxToolCallsExceededError",
        MaxHandoffsExceeded(_) => "MaxHandoffsExceededError",
        ModelTimeout => "ModelTimeoutError",
        Cancelled => "ExecutionCancelledError",
        OutputValidation(_) => "OutputValidationError",
        GuardrailTripwire { .. } => "GuardrailTripwireTriggered",
        UsageLimitExceeded(_) => "UsageLimitExceededError",
        BudgetExceeded(_) => "BudgetExceededError",
        ApprovalDecision(_) => "ApprovalDecisionError",
        RunRecovery(_) => "RunRecoveryError",
        Storage(_) => "StorageError",
        SessionConflict { .. } => "SessionConflictError",
        Serialization(_) => "StorageSerializationError",
        _ => "NexuraError",
    }
}

/// Mask credentials in text that goes into events.
pub(crate) fn redact(text: &str) -> String {
    static RES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let res = RES.get_or_init(|| {
        vec![
            (Regex::new(r"sk-[A-Za-z0-9_\-]{8,}").expect("static regex"), "sk-***"),
            (Regex::new(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}").expect("static regex"), "Bearer ***"),
            (Regex::new(r"key-[A-Za-z0-9]{8,}").expect("static regex"), "key-***"),
        ]
    });
    let mut out = text.to_string();
    for (re, rep) in res {
        out = re.replace_all(&out, *rep).into_owned();
    }
    out
}

fn tripwire_message(stage: &str, name: &str, tool: Option<&str>) -> String {
    let mut s = stage.to_string();
    if let Some(c) = s.get_mut(0..1) {
        c.make_ascii_uppercase();
    }
    match tool {
        Some(t) => format!("{s} guardrail '{name}' tripped on tool '{t}'."),
        None => format!("{s} guardrail '{name}' tripped."),
    }
}

pub(super) fn tripwire(name: &str, stage: &str, tool: Option<&str>) -> NexuraError {
    NexuraError::GuardrailTripwire { guardrail: name.to_string(), message: tripwire_message(stage, name, tool) }
}

enum Mode {
    Fresh,
    Batch(Box<ResumeBatch>),
    Recover(super::recover::RecoverPlan),
}

pub(super) async fn drive(runner: Runner, agent: Agent, start: Start, cfg: RunConfig, tx: UnboundedSender<RunEvent>) -> Result<RunResult> {
    let (mut eng, mode) = match start {
        Start::Fresh(input) => (Engine::new_fresh(runner, agent, input, cfg, tx, None).await?, Mode::Fresh),
        Start::Durable { input, durable } => (Engine::new_fresh(runner, agent, input, cfg, tx, Some(durable)).await?, Mode::Fresh),
        Start::Resume { interruption, decisions } => {
            let (eng, batch) = Engine::new_resume(runner, agent, *interruption, decisions, cfg, tx).await?;
            (eng, Mode::Batch(Box::new(batch)))
        }
        Start::Recover { run_id, opts } => {
            let (eng, plan) = Engine::new_recover(runner, agent, &run_id, *opts, tx).await?;
            (eng, Mode::Recover(plan))
        }
    };
    if let Some(j) = &eng.durable.journal {
        eng.ctx.verdicts().set_journal(j.clone()).await;
    }
    eng.emit_definition_changed();
    eng.emit_budget_scope_changed();
    // reservations made outside a model or tool call (history processors, guardrails) are linked to the run
    let run_frame = eng.budget_frame("run", false).await;
    let outcome = crate::run_budget::dispatch_scope(run_frame, async {
        match mode {
            Mode::Fresh => eng.run_fresh().await,
            Mode::Batch(batch) => eng.run_resumed(Some(*batch)).await,
            Mode::Recover(plan) => eng.run_recovery(plan).await,
        }
    })
    .await;
    let result = match outcome {
        Ok(r) => Ok(r),
        Err(Abort::Cancelled) if eng.durable.journal.as_ref().is_some_and(|j| j.is_lost()) => {
            let e = lease_lost(format!("Run '{}': the run lease was lost; this worker stopped without writing.", eng.run_id));
            eng.fail(&e).await;
            Err(e)
        }
        Err(Abort::Cancelled) => Ok(eng.finish_cancelled().await),
        Err(Abort::Error(e)) => {
            eng.fail(&e).await;
            Err(e)
        }
    };
    if let Some(j) = &eng.durable.journal {
        j.close().await;
    }
    result
}

impl Engine {
    pub(super) fn emit(&self, kind: RunEventType, data: Map<String, Value>) {
        let _ = self.tx.send(RunEvent::new(kind, self.run_id.clone(), data));
    }

    pub(super) fn emit_custom(&self, ev: CustomEvent) {
        if ev.name == crate::verdict_journal::DECISION_EVENT {
            // a decision record sent by a hook or guardrail (`verdict_journal::emit_decision`)
            if let Value::Object(record) = ev.data {
                self.emit(RunEventType::GuardrailDecision, record);
            }
            return;
        }
        self.emit(
            RunEventType::Custom,
            crate::data! {"name" => ev.name, "data" => ev.data, "agent" => ev.agent, "tool_call_id" => ev.tool_call_id, "tool_name" => ev.tool_name},
        );
    }

    /// A recovered or resumed run whose agent definition differs from the one it started with:
    /// continue, but say so (a `custom` event named `definition_changed`; a later release may refuse).
    fn emit_definition_changed(&self) {
        if let Some((stored, now)) = &self.definition_changed {
            self.emit(
                RunEventType::Custom,
                crate::data! {
                    "name" => "definition_changed",
                    "data" => json!({
                        "run_id": self.run_id,
                        "stored_digest": stored,
                        "digest": now,
                        "message": format!(
                            "Agent '{}' differs from the definition run '{}' started with (Agent::definition_digest: tools, schemas, effect classes, instructions, handoffs or output type changed). Continuing; a later release refuses this.",
                            self.root.name(), self.run_id
                        ),
                    }),
                    "agent" => self.agent.name(), "tool_call_id" => None::<String>, "tool_name" => None::<String>
                },
            );
        }
    }

    pub(super) fn flush_custom(&mut self) {
        let mut rx = self.cust_rx.take();
        if let Some(r) = rx.as_mut() {
            while let Ok(ev) = r.try_recv() {
                self.emit_custom(ev);
            }
        }
        self.cust_rx = rx;
    }

    pub(super) fn remaining(&self) -> std::result::Result<Option<Duration>, NexuraError> {
        match self.deadline {
            None => Ok(None),
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    Err(NexuraError::ModelTimeout)
                } else {
                    Ok(Some(d - now))
                }
            }
        }
    }

    /// Race `fut` against cancellation and the run deadline.
    pub(super) async fn bounded<T>(&self, fut: impl Future<Output = Result<T>>) -> R<T> {
        let remaining = self.remaining()?;
        let cancel = self.ctx.exec.cancel.clone();
        let guarded = async {
            match remaining {
                Some(d) => match tokio::time::timeout(d, fut).await {
                    Ok(r) => r.map_err(Abort::from),
                    Err(_) => Err(Abort::Error(NexuraError::ModelTimeout)),
                },
                None => fut.await.map_err(Abort::from),
            }
        };
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(Abort::Cancelled),
            r = guarded => r,
        }
    }

    // ------------------------------------------------------------------ construction

    async fn new_fresh(runner: Runner, agent: Agent, input: super::Input, cfg: RunConfig, tx: UnboundedSender<RunEvent>, durable: Option<DurableConfig>) -> Result<Self> {
        if cfg.timeout.is_some_and(|d| d.is_zero()) {
            return Err(NexuraError::Validation("timeout must be a positive number and finite, got 0".into()));
        }
        let effective_timeout = cfg.timeout.or(agent.cfg().timeout);
        let store = cfg.session_store.clone().or_else(|| runner.inner.session_store.clone());
        let mut initial_state = Map::new();
        let mut messages: Vec<Message>;
        let mut expected_revision = 0;
        if let Some(store) = &store {
            let Some(sid) = cfg.session_id.as_deref() else {
                return Err(NexuraError::Validation("Explicit session_id is required when using a session store.".into()));
            };
            if cfg.history.is_some() {
                return Err(NexuraError::Validation(
                    "Cannot provide both explicit history and a session store. Use either explicit history or persisted session history.".into(),
                ));
            }
            match store.get(sid).await? {
                Some(snap) => {
                    expected_revision = snap.revision;
                    messages = snap.messages;
                    initial_state = snap.state;
                }
                None => messages = Vec::new(),
            }
        } else {
            messages = cfg.history.clone().unwrap_or_default();
        }
        for (k, v) in &cfg.state {
            initial_state.insert(k.clone(), v.clone());
        }
        if cfg.tags.iter().any(|t| t.trim().is_empty()) {
            return Err(NexuraError::Validation("tags must be non-empty strings.".into()));
        }
        let (run_id, ckpt_store, lease_ttl, explicit_id) = match &durable {
            Some(d) => {
                if d.run_id.trim().is_empty() {
                    return Err(NexuraError::Validation("DurableConfig.run_id must be non-empty.".into()));
                }
                if d.store.execution_store().is_none() {
                    return Err(NexuraError::Validation("run_durable needs a journal-capable checkpoint store (e.g. SqliteCheckpointStore).".into()));
                }
                if d.lease_ttl.is_zero() {
                    return Err(NexuraError::Validation("lease_ttl must be positive.".into()));
                }
                (d.run_id.clone(), Some(d.store.clone()), d.lease_ttl, true)
            }
            None => (uuid::Uuid::new_v4().to_string(), runner.inner.checkpoint_store.clone(), runner.inner.lease_ttl, false),
        };
        let journaled = ckpt_store.as_ref().is_some_and(|s| s.execution_store().is_some());
        let stop = cfg.exec.cancel.child_token();
        let (cust_tx, cust_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut ctx = RunContext::new(run_id.clone(), agent.name()).wire(initial_state, cfg.metadata.clone(), cfg.deps.clone(), cust_tx);
        let mut exec = cfg.exec.clone();
        exec.run_id = Some(run_id.clone());
        exec.agent_name = Some(agent.name());
        super::budget::attach_budget(&runner.inner, &mut exec);
        if journaled {
            // lease loss cancels this child token, which stops the run's in-flight work
            exec.cancel = stop.clone();
        }
        ctx.exec = exec;
        ctx.tags = cfg.tags.clone();
        let has_system = messages.iter().any(|m| m.role == Role::System);
        if !has_system {
            let text = agent.render_instructions(&ctx);
            if !text.is_empty() {
                messages.insert(0, Message::system(text));
            }
        }
        messages.extend(input.into_messages());
        let root_system = messages.iter().find(|m| m.role == Role::System).cloned();
        let hooks = runner.composed_hooks(&agent);
        let mut eng = Self {
            runner,
            tx,
            cust_rx: Some(cust_rx),
            run_id,
            started: Instant::now(),
            deadline: effective_timeout.map(|d| Instant::now() + d),
            effective_timeout,
            ctx,
            messages,
            root: agent.clone(),
            path: vec![agent.name()],
            agent,
            hooks,
            handoffs_count: 0,
            pending_handoff: None,
            root_system,
            turn: 0,
            tool_calls_count: 0,
            requests: 0,
            usage: Usage::default(),
            output_attempts: 0,
            session_id: cfg.session_id.clone(),
            expected_revision,
            agent_started_at: 0,
            usage_by_agent: BTreeMap::new(),
            usage_by_model: BTreeMap::new(),
            offered_tools: HashMap::new(),
            offered_handoffs: HashMap::new(),
            model_called: false,
            tool_retries: Mutex::new(HashMap::new()),
            tool_cache: Mutex::new(HashMap::new()),
            session_store: store,
            stream_text: cfg.stream_text,
            unchecked: None,
            batch: Vec::new(),
            tags: cfg.tags,
            reason: None,
            durable: DurableState::new(ckpt_store.clone()),
            turn_mode: None,
            text_gate: None,
            text_shown: false,
            hook_gates: Mutex::new(HashSet::new()),
            definition_changed: None,
        };
        if journaled {
            let store = ckpt_store.expect("journaled implies a store");
            if explicit_id && store.load(&eng.run_id).await?.is_some() {
                return Err(NexuraError::RunRecovery(format!("Run '{}' already exists; use recover() or resume() to continue it.", eng.run_id)));
            }
            let journal = AgentJournal::open(store, &eng.run_id, lease_ttl, stop)?.expect("journal-capable store");
            if journal.peek().await?.is_some() {
                return Err(NexuraError::RunRecovery(format!("Run '{}' already exists; use recover() or resume() to continue it.", eng.run_id)));
            }
            let scope = eng.runner.inner.run_budget.as_ref().map(|b| b.scope());
            journal.begin_scoped(&new_lease_owner(), &eng.root.definition_digest()?, &eng.root.name(), None, scope.as_ref()).await?;
            eng.ctx.exec.workspace_id = Some(journal.workspace_id().to_string());
            journal.start_heartbeat().await;
            eng.durable.journal = Some(journal);
        }
        Ok(eng)
    }

    // ------------------------------------------------------------------ run start

    async fn run_fresh(&mut self) -> R<RunResult> {
        let agent = self.agent.clone();
        self.emit(
            RunEventType::RunStarted,
            crate::data! {
                "session_id" => self.session_id.clone().unwrap_or_else(|| self.run_id.clone()),
                "agent_name" => agent.name(),
                "max_turns" => agent.cfg().max_turns,
                "max_tool_calls" => agent.cfg().max_tool_calls,
                "tags" => self.tags.clone(),
                "timeout" => self.effective_timeout.map(|d| d.as_secs_f64()),
                "prompt" => Value::Null,
            },
        );
        self.sync_ctx();
        let hooks = self.hooks.clone();
        self.bounded(hooks.on_run_start(&self.ctx)).await?;
        self.bounded(hooks.on_agent_start(&self.ctx, &agent)).await?;
        self.emit(RunEventType::AgentStarted, crate::data! {"agent" => agent.name(), "path" => self.path.clone()});

        // Input guardrails: the starting agent's own, then hooks'.
        let user_text = self.messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.text().to_string()).unwrap_or_default();
        let mut checks: Vec<DynGuardrail> = agent.cfg().input_guardrails.clone();
        checks.extend(hooks.input_guardrails(&self.ctx, &agent));
        let recall_query = user_text.clone();
        let value = GuardValue::Text(user_text);
        for g in checks {
            let mut sink = Vec::new();
            let res = self.check_guardrail(&g, &self.ctx, "input", &value, None, &mut sink).await;
            self.flush_decisions(sink);
            let res = res?;
            if res.replacement.is_some() {
                return Err(NexuraError::Validation(format!(
                    "Input guardrail '{}' returned rewritten(); only output guardrails can rewrite.",
                    g.name()
                ))
                .into());
            }
            if res.tripwire {
                self.drain_nested();
                return Err(tripwire(&g.name(), "input", None).into());
            }
        }
        self.drain_nested();
        self.check_limits()?;
        // Memory recall: once per run, for the starting agent, never on resume or recovery.
        if let Some(memory) = agent.memory().filter(|m| m.auto_recall()) {
            if !recall_query.trim().is_empty() {
                self.sync_ctx();
                let (block, usage) = self.bounded(memory.recall_block(&self.ctx, &recall_query)).await?;
                self.durable.memory_block = block;
                if let Some(u) = usage {
                    self.usage = self.usage.add(Some(&u));
                    self.ctx.usage = self.usage.clone();
                    self.check_limits()?;
                }
            }
        }
        self.run_loop(None).await
    }

    pub(super) fn sync_ctx(&mut self) {
        self.ctx.messages = self.messages.clone();
        self.ctx.turn = self.turn;
        self.ctx.usage = self.usage.clone();
        self.ctx.agent_name = self.agent.name();
    }

    pub(super) fn flush_decisions(&self, sink: Vec<Map<String, Value>>) {
        for d in sink {
            self.emit(RunEventType::GuardrailDecision, d);
        }
    }

    /// Run one guardrail with timeout/cancel bounds and record a redacted decision.
    pub(super) async fn check_guardrail(
        &self,
        g: &DynGuardrail,
        ctx: &RunContext,
        stage: &'static str,
        value: &GuardValue,
        tool: Option<(&str, &str)>,
        sink: &mut Vec<Map<String, Value>>,
    ) -> R<GuardrailResult> {
        let t0 = Instant::now();
        let name = g.name();
        let agent = self.agent.name();
        let record = |action: &str, info: &Value, err: Option<&str>| {
            decision_record(stage, &name, action, info, t0.elapsed().as_secs_f64() * 1000.0, &agent, tool.map(|t| t.0), tool.map(|t| t.1), err)
        };
        match self.bounded(g.check(ctx, value)).await {
            Ok(res) => {
                if res.rejection.is_some() && !stage.starts_with("tool") {
                    sink.push(record("fail", &Value::Null, Some("TypeError")));
                    return Err(NexuraError::Validation(format!("Guardrail '{name}' returned rejected(); only tool guardrails can reject a call.")).into());
                }
                sink.push(record(res.action(), &res.info, None));
                Ok(res)
            }
            Err(Abort::Cancelled) => Err(Abort::Cancelled),
            Err(Abort::Error(e)) => {
                sink.push(record("fail", &Value::Null, Some(error_type(&e))));
                Err(Abort::Error(e))
            }
        }
    }

    // ------------------------------------------------------------------ accounting

    pub(super) fn drain_nested(&mut self) {
        for u in self.ctx.take_nested_usage() {
            self.usage = self.usage.add(Some(&u));
        }
        self.ctx.usage = self.usage.clone();
    }

    pub(super) fn check_limits(&self) -> R<()> {
        if let Some(l) = &self.runner.inner.usage_limits {
            l.check(self.requests, &self.usage)?;
        }
        Ok(())
    }

    fn bill(&mut self, billed: Option<&Usage>) {
        let label = self.agent.model().model_id().to_string();
        self.requests += 1;
        self.usage = self.usage.add(billed);
        let by_agent = self.usage_by_agent.entry(self.agent.name()).or_default();
        *by_agent = by_agent.add(billed);
        let by_model = self.usage_by_model.entry(label).or_default();
        *by_model = by_model.add(billed);
        self.ctx.usage = self.usage.clone();
    }

    // ------------------------------------------------------------------ results & pause points

    /// The run state as an interruption (no signature, no approval bookkeeping): the payload of
    /// every checkpoint phase. `pending` holds the calls waiting for a decision (paused) or
    /// without a result (`tools_pending`).
    pub(super) fn base_interruption(&self, pending: Vec<ToolCall>) -> RunInterruption {
        let mut i = RunInterruption::new(self.run_id.clone(), self.root.name(), self.messages.clone(), pending.clone());
        i.usage = self.usage.clone();
        i.turn = self.turn;
        i.tool_calls_count = self.tool_calls_count;
        i.session_id = self.session_id.clone();
        i.expected_revision = self.expected_revision;
        i.requests = self.requests;
        i.memory_block = self.durable.memory_block.clone();
        i.compaction_summaries = self.ctx.compaction_summaries();
        i.active_agent = (self.agent != self.root).then(|| self.agent.name());
        i.agent_path = self.path.clone();
        i.handoffs_count = self.handoffs_count;
        i.root_system = self.root_system.clone();
        i.reason = self.reason.clone();
        i.pending_handoff = self.pending_handoff.as_ref().map(|(_, r, id)| json!({"tool_call_id": id, "reason": r}));
        i.state = self.ctx.state_snapshot();
        i.question_ids = pending.iter().filter(|c| self.callable_tool(&c.name).is_some_and(|t| t.asks_user())).map(|c| c.id.clone()).collect();
        i.usage_by_agent = self.usage_by_agent.clone();
        i.usage_by_model = self.usage_by_model.clone();
        i.tags = self.tags.clone();
        i.metadata = self.ctx.metadata_snapshot();
        i.output_attempts = self.output_attempts;
        i.agent_started_at = self.agent_started_at;
        i
    }

    /// Calls of the newest assistant tool-call message that have no result yet.
    pub(super) fn unanswered_calls(&self) -> Vec<ToolCall> {
        super::recover::unanswered(&self.messages).1
    }

    pub(super) fn snapshot_value(&self, phase: &str, final_text: Option<&str>) -> Result<Value> {
        let pending = if phase == "tools_pending" { self.unanswered_calls() } else { Vec::new() };
        encode_checkpoint(phase, &self.base_interruption(pending), final_text)
    }

    fn lease_owner(&self) -> Option<String> {
        self.durable.journal.as_ref().and_then(|j| j.owner())
    }

    /// Write a checkpoint, fenced by the run's lease when it has one. After the lease is lost
    /// nothing is written.
    pub(super) async fn checkpoint_with(&self, phase: &str, final_text: Option<&str>) -> R<()> {
        let Some(store) = &self.durable.store else { return Ok(()) };
        if let Some(j) = &self.durable.journal {
            j.check()?;
        }
        let payload = self.snapshot_value(phase, final_text)?;
        let owner = self.lease_owner();
        if let Err(e) = store.save_fenced(&self.run_id, phase, &payload, owner.as_deref()).await {
            if is_any_lease_lost(&e) {
                if let Some(j) = &self.durable.journal {
                    j.note_lost();
                }
            } else {
                self.durable.ckpt_failed.store(true, Ordering::SeqCst);
            }
            return Err(e.into());
        }
        Ok(())
    }

    pub(super) async fn checkpoint(&self, phase: &str) -> R<()> {
        self.checkpoint_with(phase, None).await
    }

    pub(super) fn make_result(&self, status: RunStatus, final_output: String, output: Value, interruption: Option<RunInterruption>) -> RunResult {
        RunResult {
            run_id: self.run_id.clone(),
            final_output,
            messages: self.messages.clone(),
            events: Vec::new(),
            usage: self.usage.clone(),
            tool_calls_count: self.tool_calls_count,
            turns_count: self.turn,
            duration_seconds: self.started.elapsed().as_secs_f64(),
            status,
            output,
            interruption,
            last_agent: Some(self.agent.clone()),
            agent_path: self.path.clone(),
            state: self.ctx.state_snapshot(),
            usage_by_agent: self.usage_by_agent.clone(),
            usage_by_model: self.usage_by_model.clone(),
            tags: self.tags.clone(),
        }
    }

    pub(super) fn common_end_data(&self) -> Map<String, Value> {
        crate::data! {
            "usage" => self.usage.clone(),
            "turns" => self.turn,
            "tool_calls_count" => self.tool_calls_count,
            "messages" => self.messages.iter().map(message_to_value).collect::<Vec<_>>(),
            "last_agent" => self.agent.name(),
            "agent_path" => self.path.clone(),
            "state" => self.ctx.state_snapshot(),
            "usage_by_agent" => self.usage_by_agent.clone(),
            "usage_by_model" => self.usage_by_model.clone(),
            "tags" => self.tags.clone(),
        }
    }

    /// After the session save, before the final events: `completed` checkpoint, journal status
    /// first, then checkpoint deletion (a crash in between leaves a terminal journal plus a
    /// checkpoint that recovery finishes, never `running` without a checkpoint).
    pub(super) async fn complete_durable(&mut self, final_text: &str) -> R<()> {
        if self.durable.store.is_none() {
            return Ok(());
        }
        self.checkpoint_with("completed", Some(final_text)).await?;
        if let Some(j) = &self.durable.journal {
            j.finish(ExecutionStatus::Completed).await?;
        }
        if let Some(store) = &self.durable.store {
            // A delete that fails after the journal says `completed` leaves a completed checkpoint
            // that `recover` replays and cleans up; only a lost claim is an error.
            if let Err(e) = store.delete_fenced(&self.run_id, self.lease_owner().as_deref()).await {
                if is_any_lease_lost(&e) {
                    if let Some(j) = &self.durable.journal {
                        j.note_lost();
                    }
                    return Err(e.into());
                }
            }
        }
        Ok(())
    }

    /// The memory extraction hook after a completed run. A failing extractor never fails the
    /// run: it is reported as a `custom` event named `memory_extraction_failed`.
    pub(super) async fn extract_memory(&mut self, final_text: &str) {
        let Some(memory) = self.agent.memory().filter(|m| m.has_extractor()) else { return };
        self.sync_ctx();
        let run = crate::memory::MemoryRun {
            run_id: self.run_id.clone(),
            agent_name: self.agent.name(),
            messages: self.messages.clone(),
            final_output: final_text.to_string(),
            state: self.ctx.state_snapshot(),
        };
        if let Err(Abort::Error(err)) = self.bounded(memory.extract_after_run(&self.ctx, &run)).await {
            self.emit(RunEventType::Custom, crate::data! {"name" => "memory_extraction_failed", "data" => json!({"error": redact(&err.to_string())}), "agent" => self.agent.name()});
        }
    }

    async fn finish_cancelled(&mut self) -> RunResult {
        if let Some(i) = self.unchecked.take() {
            if i < self.messages.len() {
                self.messages.truncate(i);
            }
        }
        let mut data = self.common_end_data();
        data.insert("reason".into(), "cancelled".into());
        self.emit(RunEventType::RunCancelled, data);
        // A cancelled run keeps its checkpoint (it may be recovered later).
        self.make_result(RunStatus::Cancelled, String::new(), Value::Null, None)
    }

    async fn fail(&mut self, e: &NexuraError) {
        self.emit(RunEventType::RunFailed, crate::data! {"error" => redact(&e.to_string()), "error_type" => error_type(e)});
        // A lost lease means another worker owns the run now: write nothing. Recovery refusals
        // and failed checkpoint writes leave the stored state as it was.
        let lost = self.durable.journal.as_ref().is_some_and(|j| j.is_lost()) || is_any_lease_lost(e);
        if lost || self.durable.keep_on_fail || self.durable.ckpt_failed.load(Ordering::SeqCst) {
            return;
        }
        self.settle_terminal().await;
        if let Some(j) = &self.durable.journal {
            let _ = j.finish(ExecutionStatus::Failed).await;
        }
        if let Some(store) = &self.durable.store {
            let _ = store.delete_fenced(&self.run_id, self.lease_owner().as_deref()).await;
        }
    }

    pub(super) async fn pause(&mut self, pending: Vec<ToolCall>) -> R<Step> {
        self.pause_with(pending, Vec::new()).await
    }

    /// Pause for decisions. `in_doubt` are the step keys of calls whose outcome is unknown; their
    /// effects become indeterminate in the journal.
    pub(super) async fn pause_with(&mut self, pending: Vec<ToolCall>, in_doubt: Vec<String>) -> R<Step> {
        let inner = self.runner.inner.clone();
        let mut i = self.base_interruption(pending.clone());
        i.expires_at = ((crate::events::now_secs() + inner.approval_ttl.as_secs_f64()) * 1000.0).round() / 1000.0;
        i.action_digests = i.pending_digests()?;
        if let Some(secret) = &inner.signing_secret {
            i.signature = Some(i.sign_with(secret)?);
        }
        let payload = i.canonical_payload()?;
        i.trusted_payload = crate::interruption::Provenance(Some(payload.clone()));
        if let Some(store) = &inner.approval_store {
            store.save_approval(&i.interruption_id, &payload, i.expires_at).await?;
        }
        if let Some(store) = &self.durable.store {
            if let Some(j) = &self.durable.journal {
                j.check()?;
            }
            let owner = self.lease_owner();
            let payload = encode_checkpoint("paused", &i, None)?;
            if let Err(e) = store.save_fenced(&self.run_id, "paused", &payload, owner.as_deref()).await {
                if is_any_lease_lost(&e) {
                    if let Some(j) = &self.durable.journal {
                        j.note_lost();
                    }
                } else {
                    self.durable.ckpt_failed.store(true, Ordering::SeqCst);
                }
                return Err(e.into());
            }
        }
        if let Some(j) = &self.durable.journal {
            // a paused run holds no lease: the commit releases it
            j.pause(i.pause_reason(), &in_doubt).await?;
        }
        self.emit(
            RunEventType::RunPaused,
            crate::data! {
                "pending" => pending.iter().map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments})).collect::<Vec<_>>(),
                "interruption" => i.to_value()?,
                "last_agent" => self.agent.name(),
                "agent_path" => self.path.clone(),
            },
        );
        Ok(Step::Done(Box::new(self.make_result(RunStatus::Paused, String::new(), Value::Null, Some(i)))))
    }

    // ------------------------------------------------------------------ the loop

    pub(super) async fn run_loop(&mut self, resume: Option<ResumeBatch>) -> R<RunResult> {
        if let Some(batch) = resume {
            if let Step::Done(r) = self.run_batch_and_after(batch.calls, Some(batch.decisions)).await? {
                return Ok(*r);
            }
        }
        loop {
            let agent = self.agent.clone();
            self.unchecked = None;
            if self.ctx.exec.is_cancelled() {
                return Err(Abort::Cancelled);
            }
            self.checkpoint("model_next").await?;
            self.remaining()?;
            self.turn += 1;
            if self.turn > self.root.cfg().max_turns {
                return Err(NexuraError::MaxTurnsExceeded(self.turn - 1).into());
            }
            self.sync_ctx();
            let hooks = self.hooks.clone();
            let (checks, from_hooks) = self.output_checks(&agent, &hooks)?;
            self.text_gate = None;
            self.text_shown = false;
            self.turn_mode = None;
            if self.stream_text {
                let mode = Self::turn_mode_for(&agent, &checks, from_hooks);
                self.turn_mode = Some(mode);
                if mode != TurnMode::Passthrough {
                    self.text_gate = Some(TextGate::new(mode == TurnMode::Chunked, agent.cfg().stream_guard.clone()));
                }
            }
            let mut started = crate::data! {"turn" => self.turn, "messages_count" => self.messages.len()};
            if let Some(m @ (TurnMode::Hold | TurnMode::Chunked)) = self.turn_mode {
                started.insert("stream_guard".into(), m.as_str().into());
            }
            self.emit(RunEventType::ModelStarted, started);

            let from_hook = self.bounded(hooks.before_model(&self.ctx, &self.messages)).await?;
            let (mut response, held, hooked) = match from_hook {
                Some(r) => {
                    // The hook answered, but its tool calls still resolve against what this turn offers.
                    self.prepare_offered(&agent)?;
                    (r, Vec::new(), true)
                }
                None => {
                    let (r, held) = self.call_model(&agent, &checks).await?;
                    (r, held, false)
                }
            };
            self.model_called = true;
            let mut seen = HashSet::new();
            for tc in &response.message.tool_calls {
                if !seen.insert(tc.id.clone()) {
                    return Err(NexuraError::ProviderResponse {
                        provider: agent.model().model_id().to_string(),
                        message: format!("Model reply has more than one tool call with id '{}'; tool call ids must be unique within a reply.", tc.id),
                    }
                    .into());
                }
            }
            let billed = response.usage.clone();
            let before_calls = response.message.tool_calls.clone();
            if let Some(r) = self.bounded(hooks.after_model(&self.ctx, &response)).await? {
                response = r;
            }
            let calls_changed = response.message.tool_calls != before_calls;
            if !hooked {
                self.bill(billed.as_ref());
            }
            self.drain_nested();
            if !hooked {
                self.check_limits()?;
            }
            self.emit(
                RunEventType::ModelCompleted,
                crate::data! {
                    "turn" => self.turn,
                    "finish_reason" => response.finish_reason.clone(),
                    "usage" => if hooked { None } else { billed.clone() },
                    "has_tool_calls" => !response.message.tool_calls.is_empty(),
                    "from_hook" => hooked,
                },
            );
            self.flush_custom();

            if response.message.has_tool_calls()
                && response.message.content.as_deref().is_some_and(|t| !t.is_empty())
                && !checks.is_empty()
                && self.turn_mode != Some(TurnMode::Passthrough)
            {
                // Interim text next to tool calls must pass the output guardrails first.
                if agent.output_schema().is_some() {
                    response.message.content = None;
                } else {
                    let text = response.message.text().to_string();
                    let (checked, _) = self.output_pass(&agent, &checks, Value::String(text), "chunk").await?;
                    self.drain_nested();
                    let t = checked.as_str().unwrap_or_default().to_string();
                    self.show_rest(&agent, &t).await?;
                    response.message.content = if t.is_empty() { None } else { Some(t) };
                }
            }
            if !calls_changed {
                for d in held {
                    self.emit(RunEventType::ToolCallDelta, d);
                }
            }
            self.messages.push(response.message.clone());
            self.sync_ctx();

            let step = if response.message.tool_calls.is_empty() {
                self.final_answer(&agent, &checks).await?
            } else {
                self.tool_path(response.message.tool_calls.clone()).await?
            };
            if let Step::Done(r) = step {
                return Ok(*r);
            }
        }
    }

    // ------------------------------------------------------------------ model call

    fn tool_called_since_user(&self) -> bool {
        let from = self.agent_started_at.min(self.messages.len());
        let tail = &self.messages[from..];
        let start = tail.iter().rposition(|m| m.role == Role::User && !is_retry_feedback(m)).unwrap_or(0);
        tail[start..].iter().any(|m| m.role == Role::Tool)
    }

    fn effective_tool_choice(&self, agent: &Agent, requested: Option<&str>, offered: &[String]) -> std::result::Result<Option<ToolChoice>, NexuraError> {
        let Some(choice) = requested else { return Ok(None) };
        if choice == "auto" {
            return Ok(None);
        }
        if agent.cfg().reset_tool_choice && self.tool_called_since_user() {
            return Ok(None);
        }
        if choice == "none" {
            return Ok(if offered.is_empty() { None } else { Some(ToolChoice::None) });
        }
        if offered.is_empty() {
            return Err(NexuraError::Validation(format!("tool_choice='{choice}', but agent '{}' offers no tools on this call.", agent.name())));
        }
        let parsed = ToolChoice::parse(choice);
        if let ToolChoice::Tool(n) = &parsed {
            if !offered.contains(n) {
                return Err(NexuraError::Validation(format!(
                    "tool_choice names '{choice}', which agent '{}' does not offer on this call (offered: {}).",
                    agent.name(),
                    offered.join(", ")
                )));
            }
        }
        Ok(Some(parsed))
    }

    /// Work out which tools and handoffs are offered this turn (enabled + `prepare_tools`).
    fn prepare_offered(&mut self, agent: &Agent) -> R<Vec<nexura_core::ToolSpec>> {
        let ctx = self.ctx.clone();
        let mut enabled: Vec<AgentTool> = agent.tools().into_iter().filter(|t| t.enabled(&ctx)).collect();
        if let Some(prepare) = &agent.cfg().prepare_tools {
            let out = prepare(&ctx, enabled.clone());
            let allowed: HashSet<String> = enabled.iter().map(AgentTool::name).collect();
            let mut names = HashSet::new();
            for t in &out {
                let n = t.name();
                if !allowed.contains(&n) || !names.insert(n.clone()) {
                    return Err(NexuraError::Validation(format!("prepare_tools failed: '{n}' is not an enabled tool of agent '{}' or is listed twice.", agent.name())).into());
                }
            }
            enabled = out;
        }
        let handoffs: Vec<Handoff> = agent.handoffs().into_iter().filter(|h| h.is_enabled(&ctx)).collect();
        let mut specs: Vec<nexura_core::ToolSpec> = enabled.iter().map(AgentTool::spec).collect();
        specs.extend(handoffs.iter().map(Handoff::spec));
        self.offered_tools = enabled.into_iter().map(|t| (t.name(), t)).collect();
        self.offered_handoffs = handoffs.into_iter().map(|h| (h.name(), h)).collect();
        Ok(specs)
    }

    /// Apply the context policy to the per-call transcript and record the decision as a
    /// `custom` event named `context_decision`. Fails (after recording) when protected material
    /// overflows, or when the selection would leave no conversation message or split a tool call
    /// from its result.
    fn select_context(&mut self, selector: &ContextSelector, snapshot: Vec<Message>, specs: &[nexura_core::ToolSpec], node_id: &str, agent: &Agent) -> R<Vec<Message>> {
        let scope = SelectScope { run_id: Some(self.run_id.clone()), node_id: Some(node_id.to_string()), ..SelectScope::default() };
        let tools: Vec<Value> = specs.iter().filter_map(|s| serde_json::to_value(s).ok()).collect();
        let answered: HashSet<String> = snapshot.iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.clone()).collect();
        let emit = |this: &Self, record: &crate::context::ContextDecisionRecord| {
            this.emit(
                RunEventType::Custom,
                crate::data! {"name" => "context_decision", "data" => record.to_dict(), "agent" => agent.name(), "tool_call_id" => None::<String>, "tool_name" => None::<String>},
            );
        };
        let bundle = match selector.select_messages(&snapshot, Some(tools), &scope) {
            Ok(b) => b,
            Err(ContextError::Overflow(o)) => {
                emit(self, &o.decision_record);
                return Err(NexuraError::Validation(o.message).into());
            }
            Err(e) => return Err(NexuraError::from(e).into()),
        };
        emit(self, &bundle.decision_record);
        let out = bundle.messages;
        if !out.iter().any(|m| m.role != Role::System) {
            return Err(NexuraError::Validation("Context selection removed every conversation message; raise max_context_tokens.".into()).into());
        }
        check_tool_pairs(&out, "context_selection", &answered)?;
        Ok(out)
    }

    /// The agent's output guardrails in this run (its own, then those its hooks contribute) and
    /// whether hooks contributed any. An agent that asked for `passthrough` is refused when one
    /// of them must check streamed text first.
    pub(super) fn output_checks(&self, agent: &Agent, hooks: &ComposedHooks) -> R<(Vec<DynGuardrail>, bool)> {
        let mut checks: Vec<DynGuardrail> = agent.cfg().output_guardrails.clone();
        let extra = hooks.output_guardrails(&self.ctx, agent);
        let from_hooks = !extra.is_empty();
        checks.extend(extra);
        if agent.cfg().stream_guard.mode == crate::stream_guard::StreamGuardMode::Passthrough {
            if let Some(g) = checks.iter().find(|g| g.no_passthrough()) {
                return Err(NexuraError::Validation(format!(
                    "Agent '{}' uses stream_guard='passthrough', but its output guardrail '{}' must check streamed text before it is shown. Use stream_guard='auto', 'hold' or 'chunked'.",
                    agent.name(),
                    g.name()
                ))
                .into());
            }
        }
        Ok((checks, from_hooks))
    }

    fn turn_mode_for(agent: &Agent, checks: &[DynGuardrail], from_hooks: bool) -> TurnMode {
        resolve_mode(
            &agent.cfg().stream_guard,
            !checks.is_empty(),
            from_hooks,
            agent.output_schema().is_some(),
            !checks.is_empty() && checks.iter().all(|g| g.chunk_safe()),
        )
    }

    /// `chunked`: check every complete window of RAW text with the output guardrails and show what
    /// passed as `text_delta` (`checked: true`). Window usage counts at once and the usage limits
    /// are checked after every window, before anything more is shown. A trip, a guardrail error or
    /// a limit ends the run after its events; the window is never shown.
    async fn stream_windows(&mut self, agent: &Agent, checks: &[DynGuardrail]) -> R<()> {
        loop {
            let Some((start, end)) = self.text_gate.as_ref().and_then(TextGate::next_window) else { return Ok(()) };
            let window = self.text_gate.as_ref().map(|g| g.raw_slice(start, end)).unwrap_or_default();
            let (checked, _) = self.output_pass(agent, checks, Value::String(window), "chunk").await?;
            self.drain_nested();
            self.check_limits()?;
            let checked = checked.as_str().unwrap_or_default().to_string();
            let shown = self.text_gate.as_mut().map(|g| g.accept(start, end, &checked)).unwrap_or_default();
            if !shown.is_empty() {
                self.text_shown = true;
                self.emit(RunEventType::TextDelta, crate::data! {"turn" => self.turn, "text" => shown, "checked" => true});
            }
        }
    }

    /// `chunked`: after the whole raw text passed, show what is not shown yet. Shown text cannot
    /// be taken back: a checked text that does not start with it fails closed (a tripwire named
    /// `stream_guard`).
    pub(super) async fn show_rest(&mut self, agent: &Agent, checked_text: &str) -> R<()> {
        let Some(gate) = self.text_gate.as_mut().filter(|g| g.is_chunked() && g.held()) else { return Ok(()) };
        match gate.show_rest(checked_text) {
            Some(rest) => {
                if !rest.is_empty() {
                    self.text_shown = true;
                    self.emit(RunEventType::TextDelta, crate::data! {"turn" => self.turn, "text" => rest, "checked" => true});
                }
                Ok(())
            }
            None => {
                self.drain_nested();
                Err(self.stream_conflict(agent))
            }
        }
    }

    /// The tripwire (with its decision and `guardrail_tripped` events) for text that was shown
    /// before a check that contradicts it.
    fn stream_conflict(&self, agent: &Agent) -> Abort {
        let record = decision_record("output", "stream_guard", "fail", &json!({"reason": "stream_conflict"}), 0.0, &agent.name(), None, None, None);
        self.emit(RunEventType::GuardrailDecision, record);
        self.emit_tripped(agent, "stream_guard", "final");
        tripwire("stream_guard", "output", None).into()
    }

    fn emit_tripped(&self, agent: &Agent, guardrail: &str, phase: &str) {
        self.emit(
            RunEventType::GuardrailTripped,
            crate::data! {
                "stage" => "output", "guardrail" => guardrail, "agent" => agent.name(), "turn" => self.turn, "phase" => phase,
                "stream_guard" => self.turn_mode.map(|m| m.as_str()), "shown" => self.text_shown
            },
        );
    }

    async fn call_model(&mut self, agent: &Agent, checks: &[DynGuardrail]) -> R<(ModelResponse, Vec<Map<String, Value>>)> {
        // 1. offered tools and handoffs
        let ctx = self.ctx.clone();
        let specs = self.prepare_offered(agent)?;
        let offered_names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();

        // 2. snapshot transcript through history processors
        let summaries_before = ctx.compaction_summaries();
        let mut snapshot = apply_processors(&agent.cfg().history_processors, &ctx, self.messages.clone()).await?;
        if ctx.compaction_summaries() != summaries_before {
            // a new compaction summary exists: account its usage and checkpoint it before the main
            // request, so recovery reuses it instead of calling the summary model again
            self.drain_nested();
            self.checkpoint("model_next").await?;
        }
        if !self.durable.memory_block.is_empty() {
            // the recalled block goes into the system instructions of this request only
            match snapshot.iter_mut().find(|m| m.role == Role::System) {
                Some(m) => m.content = Some(format!("{}\n\n{}", m.content.clone().unwrap_or_default(), self.durable.memory_block)),
                None => snapshot.insert(0, Message::system(self.durable.memory_block.clone())),
            }
        }

        // 2b. context selection (agent policy, else the runner default)
        let node_id = format!("{}:turn-{}", agent.name(), self.turn);
        if let Some(selector) = agent.cfg().context_selector.clone().or_else(|| self.runner.inner.context_selector.clone()) {
            snapshot = self.select_context(&selector, snapshot, &specs, &node_id, agent)?;
        }

        // 3. settings
        let settings = self.runner.inner.model_settings.merged(&agent.cfg().model_settings);
        let choice = self.effective_tool_choice(agent, settings.tool_choice.as_deref(), &offered_names)?;
        let native = agent.native_output_schema();
        let mut req = GenerationRequest::new(snapshot).with_tools(specs);
        if let Some(s) = native.clone() {
            req = req.with_schema(agent.cfg().output_name.clone(), s);
        }
        settings.apply(&mut req);
        req.tool_choice = choice;
        req.timeout = self.remaining()?;
        let model = agent.model();
        let mut exec = self.ctx.exec.clone();
        exec.run_id = Some(self.run_id.clone());
        exec.agent_name = Some(agent.name());
        exec.node_id = Some(node_id);

        // 4. budget admission: reservations made inside are linked to this model step
        let frame = self.budget_frame(&format!("turn:{}/model", self.turn), false).await;
        crate::run_budget::dispatch_scope(frame, async {
            let reservation = match &exec.budget {
                Some(b) => Some((b.clone(), b.admit(model.model_id(), req.estimate_tokens(), "agent.model").await?)),
                None => None,
            };
            let can_stream = model.capabilities().can_stream;
            let result = if self.stream_text && can_stream {
                self.consume_stream(agent, &*model, req, &exec, checks).await
            } else {
                let r = self.bounded(model.generate(req, &exec)).await;
                r.map(|r| (r, Vec::new()))
            };
            if let Some((b, id)) = reservation {
                let usage = result.as_ref().ok().and_then(|(r, _)| r.usage.clone());
                let _ = b.settle(id, model.model_id(), usage.as_ref(), result.is_err()).await;
            }
            result
        })
        .await
    }

    async fn consume_stream(
        &mut self,
        agent: &Agent,
        model: &dyn nexura_core::ChatModel,
        req: GenerationRequest,
        exec: &nexura_core::ExecutionContext,
        checks: &[DynGuardrail],
    ) -> R<(ModelResponse, Vec<Map<String, Value>>)> {
        // `hold` / `chunked` turns keep the raw text (and the tool-call deltas) back until checked
        let gated = self.text_gate.is_some();
        let mut stream = self.bounded(model.stream(req, exec)).await?;
        let typed = agent.output_schema().is_some();
        let mut text = String::new();
        let mut thinking = String::new();
        let mut thinking_sig: Option<String> = None;
        let mut asm = ToolCallAssembler::default();
        let mut usage: Option<Usage> = None;
        let mut finish: Option<String> = None;
        let mut pdata = Map::new();
        let mut held: Vec<Map<String, Value>> = Vec::new();
        let mut seen_ids: HashMap<usize, (Option<String>, Option<String>)> = HashMap::new();
        let mut tool_seen = false;
        let mut last_partial: Option<Value> = None;
        loop {
            let next = self.bounded(async { Ok::<_, NexuraError>(stream.next().await) }).await?;
            let Some(delta) = next else { break };
            let delta = delta?;
            match &delta {
                StreamDelta::TextDelta { text: t } => {
                    text.push_str(t);
                    if let Some(gate) = self.text_gate.as_mut() {
                        gate.add(t);
                        if gate.is_chunked() {
                            self.stream_windows(agent, checks).await?;
                        }
                    } else {
                        self.text_shown = true;
                        self.emit(RunEventType::TextDelta, crate::data! {"turn" => self.turn, "text" => t});
                        if typed && !tool_seen {
                            if let Some(p) = parse_partial(&text) {
                                if last_partial.as_ref() != Some(&p) {
                                    self.emit(RunEventType::PartialOutput, crate::data! {"turn" => self.turn, "output" => p.clone()});
                                    last_partial = Some(p);
                                }
                            }
                        }
                    }
                }
                StreamDelta::ThinkingDelta { text: t, signature } => {
                    thinking.push_str(t);
                    if signature.is_some() {
                        thinking_sig = signature.clone();
                    }
                }
                StreamDelta::ToolCallDelta { index, id, name, arguments_delta } => {
                    tool_seen = true;
                    asm.feed(&delta)?;
                    let entry = seen_ids.entry(*index).or_default();
                    let mut new_info = false;
                    if let Some(i) = id.as_ref().filter(|s| !s.is_empty()) {
                        new_info |= entry.0.as_ref() != Some(i);
                        entry.0 = Some(i.clone());
                    }
                    if let Some(n) = name.as_ref().filter(|s| !s.is_empty()) {
                        new_info |= entry.1.as_ref() != Some(n);
                        entry.1 = Some(n.clone());
                    }
                    let has_args = arguments_delta.as_deref().is_some_and(|s| !s.is_empty());
                    if has_args || new_info {
                        let d = crate::data! {
                            "turn" => self.turn, "index" => *index, "id" => entry.0.clone(), "name" => entry.1.clone(),
                            "arguments_delta" => arguments_delta.clone()
                        };
                        if gated {
                            held.push(d);
                        } else {
                            self.emit(RunEventType::ToolCallDelta, d);
                        }
                    }
                }
                StreamDelta::ProviderData { key, value } => {
                    pdata.insert(key.clone(), value.clone());
                }
                StreamDelta::Usage { usage: u } => usage = Some(u.clone()),
                StreamDelta::Finish { reason, .. } => {
                    if finish.as_deref() != Some("refusal") && reason.is_some() {
                        finish = reason.clone();
                    }
                }
            }
        }
        let calls = asm.finish()?;
        if typed && !gated && calls.is_empty() && finish.as_deref() != Some("refusal") {
            if let Some(p) = parse_partial(&text) {
                if last_partial.as_ref() != Some(&p) {
                    self.emit(RunEventType::PartialOutput, crate::data! {"turn" => self.turn, "output" => p});
                }
            }
        }
        if finish.as_deref() == Some("refusal") && !text.is_empty() {
            text = format!("Model Refusal: {text}");
        }
        if !thinking.is_empty() && !pdata.contains_key("thinking") {
            pdata.insert("thinking".into(), json!([{"type": "thinking", "thinking": thinking, "signature": thinking_sig}]));
        }
        let mut msg = Message::assistant_tool_calls(if text.is_empty() { None } else { Some(text) }, calls);
        if !pdata.is_empty() {
            msg.provider_data = Some(Value::Object(pdata));
        }
        Ok((ModelResponse { message: msg, usage, finish_reason: finish, response_id: None, response_model: None }, held))
    }

    // ------------------------------------------------------------------ final answer

    pub(super) fn parse_output(&self, agent: &Agent, text: &str, hide: bool) -> std::result::Result<Value, String> {
        static FENCE: OnceLock<Regex> = OnceLock::new();
        let fence = FENCE.get_or_init(|| Regex::new(r"(?s)^\s*```(?:json)?\s*(.*?)\s*```\s*$").expect("static regex"));
        let body = match fence.captures(text) {
            Some(c) => c.get(1).map(|m| m.as_str().to_string()).unwrap_or_default(),
            None => text.trim().to_string(),
        };
        let Some(schema) = agent.output_schema() else { return Ok(Value::String(text.to_string())) };
        let value: Value = serde_json::from_str(&body).map_err(|e| format!("the reply is not valid JSON ({e})"))?;
        let errors = validate_instance(schema, &value, !hide);
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
        if let Some(check) = &agent.cfg().output_check {
            check(&value).map_err(|m| if hide { "the reply does not match the output type".to_string() } else { m })?;
        }
        Ok(value)
    }

    fn withhold_rejected(&mut self, checks: &[DynGuardrail]) {
        if !checks.is_empty() {
            if let Some(last) = self.messages.last_mut() {
                last.content = Some(WITHHELD.to_string());
            }
        }
    }

    async fn final_answer(&mut self, agent: &Agent, checks: &[DynGuardrail]) -> R<Step> {
        self.unchecked = Some(self.messages.len() - 1);
        let mut final_text = self.messages.last().map(|m| m.text().to_string()).unwrap_or_default();
        let typed = agent.output_schema().is_some();
        let mut output = if typed {
            match self.parse_output(agent, &final_text, !checks.is_empty()) {
                Ok(v) => v,
                Err(msg) => {
                    if self.output_attempts < agent.cfg().output_retries {
                        self.output_attempts += 1;
                        self.withhold_rejected(checks);
                        self.messages.push(Message::user(format!("{OUTPUT_RETRY_PREFIX}{msg}{OUTPUT_RETRY_SUFFIX}")));
                        self.emit(RunEventType::Retry, crate::data! {"reason" => "output_validation", "error" => msg});
                        return Ok(Step::Continue);
                    }
                    let raw_hidden = !checks.is_empty();
                    let _ = raw_hidden;
                    return Err(NexuraError::OutputValidation(format!("Output failed validation after {} attempt(s): {msg}", self.output_attempts + 1)).into());
                }
            }
        } else {
            Value::String(final_text.clone())
        };
        let validators = agent.cfg().output_validators.clone();
        for v in validators {
            let fut = v.validate(&self.ctx, output.clone());
            match self.bounded(fut).await {
                Ok(new) => output = new,
                Err(Abort::Error(NexuraError::ModelRetry(m))) => {
                    if self.output_attempts < agent.cfg().output_retries {
                        self.output_attempts += 1;
                        self.withhold_rejected(checks);
                        self.messages.push(Message::user(format!("{VALIDATOR_RETRY_PREFIX}{m}{VALIDATOR_RETRY_SUFFIX}")));
                        self.emit(RunEventType::Retry, crate::data! {"reason" => "output_validator", "error" => m});
                        return Ok(Step::Continue);
                    }
                    return Err(NexuraError::OutputValidation(format!("Output validator rejected the answer: {m}")).into());
                }
                Err(e) => return Err(e),
            }
        }
        if !typed {
            if let Value::String(s) = &output {
                if *s != final_text {
                    final_text = s.clone();
                    if let Some(last) = self.messages.last_mut() {
                        last.content = Some(final_text.clone());
                    }
                }
            }
        }
        let r = self.finish_run(agent, checks, final_text, output, false).await?;
        Ok(Step::Done(Box::new(r)))
    }

    /// Run the output guardrails in order; returns the (possibly rewritten) value.
    pub(super) async fn output_pass(&mut self, agent: &Agent, checks: &[DynGuardrail], value: Value, phase: &str) -> R<(Value, bool)> {
        let typed = agent.output_schema().is_some();
        let mut current = value;
        let mut rewritten = false;
        for g in checks {
            let gv = if typed { GuardValue::Json(current.clone()) } else { GuardValue::Text(current.as_str().map(str::to_string).unwrap_or_else(|| current.to_string())) };
            let mut sink = Vec::new();
            let res = self.check_guardrail(g, &self.ctx, "output", &gv, None, &mut sink).await;
            self.flush_decisions(sink);
            let res = res?;
            if res.tripwire {
                self.drain_nested();
                self.emit_tripped(agent, &g.name(), phase);
                return Err(tripwire(&g.name(), "output", None).into());
            }
            if let Some(new) = res.replacement {
                if typed {
                    return Err(NexuraError::Validation(
                        "An output guardrail returned a rewritten text for an agent with output_type; rewriting supports text only.".into(),
                    )
                    .into());
                }
                current = Value::String(new);
                rewritten = true;
            }
        }
        Ok((current, rewritten))
    }

    pub(super) async fn finish_run(&mut self, agent: &Agent, _turn_checks: &[DynGuardrail], final_text: String, output: Value, from_tool: bool) -> R<RunResult> {
        // The guardrails that apply now: a hook may contribute different ones than at the start of the turn.
        let hooks = self.hooks.clone();
        let (checks, from_hooks) = self.output_checks(agent, &hooks)?;
        let checks: &[DynGuardrail] = &checks;
        if !from_tool && self.turn_mode == Some(TurnMode::Passthrough) && self.text_shown {
            // The turn streamed its text because no output guardrail applied when it started, but
            // one applies now (a hook that changed its answer): what was shown was never checked.
            if Self::turn_mode_for(agent, checks, from_hooks) != TurnMode::Passthrough {
                return Err(self.stream_conflict(agent));
            }
        }
        let (output, rewritten) = self.output_pass(agent, checks, output, "final").await?;
        let mut final_text = final_text;
        let mut output = output;
        if rewritten {
            let new = output.as_str().unwrap_or_default().to_string();
            final_text = new.clone();
            output = Value::String(new.clone());
            if !from_tool {
                if let Some(last) = self.messages.last_mut() {
                    last.content = Some(new);
                }
            }
        }
        self.drain_nested();
        self.check_limits()?;
        if !from_tool {
            // the rest of a chunked reply is shown only now, after the whole raw answer passed
            self.show_rest(agent, &final_text).await?;
        }
        self.emit(RunEventType::FinalOutput, crate::data! {"output" => final_text.clone()});
        // The starting agent's system message is restored for later runs of the session.
        let stored: Vec<Message> = if self.path.len() > 1 {
            self.root_system.iter().cloned().chain(self.messages.iter().filter(|m| m.role != Role::System).cloned()).collect()
        } else {
            self.messages.clone()
        };
        if let (Some(store), Some(sid)) = (&self.session_store, &self.session_id) {
            let state = self.ctx.state_snapshot();
            store.save(sid, &stored, self.expected_revision, Some(&state)).await?;
        }
        self.unchecked = None;
        self.settle_terminal().await;
        self.complete_durable(&final_text).await?;
        self.extract_memory(&final_text).await;
        let hooks = self.hooks.clone();
        self.sync_ctx();
        self.bounded(hooks.on_agent_end(&self.ctx, agent, Some(&output))).await?;
        self.bounded(hooks.on_run_end(&self.ctx, &output)).await?;
        self.flush_custom();
        let mut data = self.common_end_data();
        data.insert("output".into(), final_text.clone().into());
        data.insert("output_value".into(), output.clone());
        self.emit(RunEventType::RunCompleted, data);
        Ok(self.make_result(RunStatus::Completed, final_text, output, None))
    }

    // ------------------------------------------------------------------ handoffs

    pub(super) fn callable_tool(&self, name: &str) -> Option<AgentTool> {
        if self.model_called {
            self.offered_tools.get(name).cloned()
        } else {
            self.agent.tool_named(name)
        }
    }

    pub(super) fn callable_handoff(&self, name: &str) -> Option<Handoff> {
        if self.model_called {
            self.offered_handoffs.get(name).cloned()
        } else {
            self.agent.handoff_named(name)
        }
    }

    pub(super) fn push_tool_message(&mut self, call: &ToolCall, text: String, is_error: bool) {
        self.messages.push(Message::tool(&nexura_core::ToolResult { tool_call_id: call.id.clone(), name: call.name.clone(), content: text, is_error }));
    }

    pub(super) async fn dispatch_handoff(&mut self, call: &ToolCall, handoff: Handoff) -> R<()> {
        if let Some((first, _, _)) = &self.pending_handoff {
            let text = format!("Ignored: only one handoff per turn; already transferring to {}.", first.agent.name());
            self.push_tool_message(call, text, true);
            self.checkpoint("tools_pending").await?;
            return Ok(());
        }
        let limit = self.runner.inner.max_handoffs.unwrap_or(self.root.cfg().max_handoffs);
        if self.handoffs_count + 1 > limit {
            return Err(NexuraError::MaxHandoffsExceeded(self.handoffs_count + 1).into());
        }
        let reason = handoff.reason(&call.arguments)?;
        self.handoffs_count += 1;
        let target = handoff.agent.name();
        self.pending_handoff = Some((handoff.clone(), reason.clone(), call.id.clone()));
        self.push_tool_message(call, format!("Transferred to {target}."), false);
        self.checkpoint("tools_pending").await?;
        if let Some(cb) = &handoff.on_handoff {
            let input = if handoff.input_schema.is_some() { call.arguments.clone() } else { Value::String(reason) };
            let ctx = self.ctx.for_tool(&call.id, &call.name, 0, String::new(), self.messages.clone(), None);
            self.bounded(cb(ctx, input)).await.map_err(|e| match e {
                Abort::Error(NexuraError::ToolExecution { .. }) | Abort::Cancelled => e,
                Abort::Error(other) => Abort::Error(NexuraError::ToolExecution { tool: call.name.clone(), message: other.to_string() }),
            })?;
        }
        Ok(())
    }

    /// Switch to the handoff target (after the whole batch has results).
    pub(super) async fn apply_handoff(&mut self) -> R<bool> {
        let Some((handoff, reason, call_id)) = self.pending_handoff.take() else { return Ok(false) };
        let source = self.agent.clone();
        let target = handoff.agent.clone();
        let mut body: Vec<Message> = self.messages.iter().filter(|m| m.role != Role::System).cloned().collect();
        if let Some(filter) = &handoff.input_filter {
            let filtered = filter(body.clone());
            let called: HashSet<String> = filtered.iter().flat_map(|m| m.tool_calls.iter().map(|t| t.id.clone())).collect();
            let answered: HashSet<String> = filtered.iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.clone()).collect();
            if called != answered {
                let mut unanswered: Vec<&String> = called.difference(&answered).collect();
                let mut orphans: Vec<&String> = answered.difference(&called).collect();
                unanswered.sort();
                orphans.sort();
                return Err(NexuraError::Validation(format!(
                    "input_filter of handoff '{}' broke the transcript: every tool call must keep its result. Unanswered: {unanswered:?}; orphan results: {orphans:?}.",
                    handoff.name()
                ))
                .into());
            }
            body = filtered;
        }
        let hooks_old = self.hooks.clone();
        self.sync_ctx();
        self.bounded(hooks_old.on_agent_end(&self.ctx, &source, None)).await?;
        self.ctx.agent_name = target.name();
        if handoff.input_schema.is_some() {
            let parsed: Value = serde_json::from_str(&reason).unwrap_or(Value::Null);
            self.ctx.metadata_set("handoff_input", parsed);
        } else {
            self.ctx.metadata_remove("handoff_input");
        }
        let system = target.render_instructions(&self.ctx);
        let mut messages = Vec::new();
        if !system.is_empty() {
            messages.push(Message::system(system));
        }
        messages.extend(body);
        self.messages = messages;
        self.agent = target.clone();
        self.agent_started_at = self.messages.len();
        self.output_attempts = 0;
        self.durable.memory_block.clear();
        self.path.push(target.name());
        self.hooks = self.runner.composed_hooks(&target);
        self.sync_ctx();
        let hooks = self.hooks.clone();
        self.bounded(hooks.on_handoff(&self.ctx, &source, &target)).await?;
        self.bounded(hooks.on_agent_start(&self.ctx, &target)).await?;
        self.emit(
            RunEventType::Handoff,
            crate::data! {"from" => source.name(), "to" => target.name(), "reason" => reason, "tool_call_id" => call_id, "path" => self.path.clone()},
        );
        self.emit(RunEventType::AgentStarted, crate::data! {"agent" => target.name(), "path" => self.path.clone()});
        Ok(true)
    }

    // ------------------------------------------------------------------ tool_use_behavior

    pub(super) async fn stop_at_tool(&mut self) -> R<Step> {
        let agent = self.agent.clone();
        let behavior = agent.cfg().tool_use_behavior.clone();
        let candidates: Vec<&BatchEntry> = match &behavior {
            ToolUseBehavior::RunLlmAgain => return Ok(Step::Continue),
            ToolUseBehavior::StopOnFirstTool => self.batch.iter().collect(),
            ToolUseBehavior::StopAtTools(names) => self.batch.iter().filter(|e| names.contains(&e.name)).collect(),
        };
        let Some(entry) = candidates.into_iter().find(|e| e.ok) else { return Ok(Step::Continue) };
        let text = entry.text.clone();
        let mut checks: Vec<DynGuardrail> = agent.cfg().output_guardrails.clone();
        checks.extend(self.hooks.output_guardrails(&self.ctx, &agent));
        let mut output = if agent.output_schema().is_some() {
            self.parse_output(&agent, &text, !checks.is_empty()).map_err(|m| {
                NexuraError::OutputValidation(format!("The tool result chosen as the final output does not match output_type: {m}"))
            })?
        } else {
            Value::String(text.clone())
        };
        for v in agent.cfg().output_validators.clone() {
            match self.bounded(v.validate(&self.ctx, output.clone())).await {
                Ok(new) => output = new,
                Err(Abort::Error(NexuraError::ModelRetry(m))) => {
                    return Err(NexuraError::OutputValidation(format!("Output validator rejected the tool result: {m}")).into());
                }
                Err(e) => return Err(e),
            }
        }
        let final_text = output.as_str().map(str::to_string).unwrap_or(text);
        let r = self.finish_run(&agent, &checks, final_text, output, true).await?;
        Ok(Step::Done(Box::new(r)))
    }
}
