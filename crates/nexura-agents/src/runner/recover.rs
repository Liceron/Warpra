//! Durable recovery: rebuilding a run from its checkpoint, settling tool calls that may have
//! executed before a crash, and applying human outcomes (spec 6.5).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use nexura_core::{Message, NexuraError, Result, Role, ToolCall, ToolEffect};
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use super::engine::{DurableState, Engine, EngineDecisions, ResumeBatch, Step, R, UNKNOWN_RESULT};
use super::resume::{resolve_active_agent, resolve_decisions};
use super::{RunConfig, RunStatus, Runner};
use crate::agent::Agent;
use crate::checkpoint::CheckpointStore;
use crate::context::RunContext;
use crate::durable::{
    call_step_key, decode_checkpoint, is_any_lease_lost, idempotency_key_for, new_lease_owner, AgentJournal, EffectResolution, EffectStatus, OnUncertain, ReconcileResult, RecoverOptions, ResolvedOutcome,
    StepIntent, DEFAULT_WORKSPACE,
};
use crate::events::{RunEvent, RunEventType};
use crate::hooks::Hooks;
use crate::interruption::{Approval, ApproveSpec, Decisions, RunInterruption};
use crate::tool::AgentTool;

/// What recovery found and what to do about it.
pub(super) enum RecoverPlan {
    /// The `completed` phase: replay the final events (no model call, no second session save).
    Replay(String),
    /// A pause nobody has decided yet: return it again.
    Paused(Box<RunInterruption>),
    /// A resume claimed the approval, stopped before dispatching anything under it, and the claim
    /// expired: ask again for the same calls with a fresh interruption.
    Repause(Box<RunInterruption>),
    /// Continue: `None` = request the model again, `Some` = settle and run the unanswered calls.
    Continue(Option<Box<ResumeBatch>>),
}

#[derive(Default)]
pub(super) struct Settled {
    /// Calls that may have executed and cannot be proven either way, with their step key.
    pub in_doubt: Vec<(ToolCall, Option<String>)>,
    /// Calls whose effect did not happen but whose approval was spent: they need a fresh one.
    pub reapprove: Vec<ToolCall>,
}

pub(super) enum Next {
    Paused(Box<Step>),
    Go(Box<ResumeBatch>),
}

/// The newest assistant message with tool calls and those of its calls without a result.
pub(super) fn unanswered(messages: &[Message]) -> (Option<usize>, Vec<ToolCall>) {
    let Some(idx) = messages.iter().rposition(|m| m.role == Role::Assistant && m.has_tool_calls()) else {
        return (None, Vec::new());
    };
    let answered: HashSet<&str> = messages[idx + 1..].iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.as_deref()).collect();
    (Some(idx), messages[idx].tool_calls.iter().filter(|c| !answered.contains(c.id.as_str())).cloned().collect())
}

/// Text of a recorded result: strings pass through, `null` is empty, other JSON is serialized.
pub(super) fn result_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn effect_rank(e: ToolEffect) -> u8 {
    match e {
        ToolEffect::Pure => 0,
        ToolEffect::Idempotent => 1,
        ToolEffect::Reconcilable => 2,
        ToolEffect::NonIdempotent => 3,
    }
}

/// The promise a call was sent under decides: a tool re-declared after the crash can only make
/// recovery stricter, never looser.
fn stricter(a: ToolEffect, b: ToolEffect) -> ToolEffect {
    if effect_rank(a) >= effect_rank(b) {
        a
    } else {
        b
    }
}

/// `ResolvedOutcome`s recorded in an approval claim.
fn claim_outcomes(claim: &Value) -> std::collections::BTreeMap<String, ResolvedOutcome> {
    let mut out = std::collections::BTreeMap::new();
    for (id, v) in claim.get("outcomes").and_then(Value::as_object).into_iter().flatten() {
        let resolution = match v.get("resolution").and_then(Value::as_str) {
            Some("confirmed") => EffectResolution::Confirmed,
            Some("failed") => EffectResolution::Failed,
            _ => EffectResolution::NotApplied,
        };
        out.insert(
            id.clone(),
            ResolvedOutcome { result: v.get("result").cloned().unwrap_or(Value::Null), resolution, reason: v.get("reason").and_then(Value::as_str).unwrap_or_default().to_string() },
        );
    }
    out
}

fn busy(run_id: &str) -> NexuraError {
    NexuraError::RunRecovery(format!("Run '{run_id}' is being executed by another caller."))
}

impl Engine {
    /// Rebuild the run state of `intr` (shared by `resume` and `recover`). `messages` is the
    /// transcript to continue with (resume may have edited approved arguments).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebuild(
        runner: Runner,
        root: Agent,
        active: Agent,
        intr: &RunInterruption,
        messages: Vec<Message>,
        cfg: &RunConfig,
        tx: UnboundedSender<RunEvent>,
        durable: DurableState,
        stop: Option<tokio_util::sync::CancellationToken>,
    ) -> Engine {
        let (cust_tx, cust_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut ctx = RunContext::new(intr.run_id.clone(), active.name()).wire(intr.state.clone(), intr.metadata.clone(), cfg.deps.clone(), cust_tx);
        ctx.load_compaction_summaries(&intr.compaction_summaries);
        let mut exec = cfg.exec.clone();
        exec.run_id = Some(intr.run_id.clone());
        exec.agent_name = Some(active.name());
        super::budget::attach_budget(&runner.inner, &mut exec);
        if let Some(s) = stop {
            exec.cancel = s;
        }
        if let Some(j) = &durable.journal {
            exec.workspace_id = Some(j.workspace_id().to_string());
        }
        ctx.exec = exec;
        ctx.tags = intr.tags.clone();
        let store = cfg.session_store.clone().or_else(|| runner.inner.session_store.clone());
        let effective_timeout = cfg.timeout.or(root.cfg().timeout);
        let path = if intr.agent_path.is_empty() { vec![root.name()] } else { intr.agent_path.clone() };
        let hooks = runner.composed_hooks(&active);
        // a handoff chosen but not yet applied
        let pending_handoff = intr.pending_handoff.as_ref().and_then(|v| {
            let id = v.get("tool_call_id")?.as_str()?.to_string();
            let reason = v.get("reason").and_then(Value::as_str).unwrap_or_default().to_string();
            let call = messages.iter().flat_map(|m| m.tool_calls.iter()).find(|c| c.id == id)?;
            Some((active.handoff_named(&call.name)?, reason, id))
        });
        let started = intr.agent_started_at.min(messages.len());
        let mut durable = durable;
        durable.memory_block = intr.memory_block.clone();
        let mut eng = Engine {
            runner,
            tx,
            cust_rx: Some(cust_rx),
            run_id: intr.run_id.clone(),
            started: Instant::now(),
            deadline: effective_timeout.map(|d| Instant::now() + d),
            effective_timeout,
            ctx,
            messages: Vec::new(),
            agent: active,
            root,
            hooks,
            path,
            handoffs_count: intr.handoffs_count,
            pending_handoff,
            root_system: intr.root_system.clone(),
            turn: intr.turn,
            tool_calls_count: intr.tool_calls_count,
            requests: intr.requests,
            usage: intr.usage.clone(),
            output_attempts: intr.output_attempts,
            session_id: intr.session_id.clone().or(cfg.session_id.clone()),
            expected_revision: intr.expected_revision,
            agent_started_at: started,
            usage_by_agent: intr.usage_by_agent.clone(),
            usage_by_model: intr.usage_by_model.clone(),
            offered_tools: HashMap::new(),
            offered_handoffs: HashMap::new(),
            model_called: false,
            tool_retries: parking_lot::Mutex::new(HashMap::new()),
            tool_cache: parking_lot::Mutex::new(HashMap::new()),
            session_store: store,
            stream_text: cfg.stream_text,
            unchecked: None,
            batch: Vec::new(),
            tags: intr.tags.clone(),
            reason: None,
            durable,
            turn_mode: None,
            text_gate: None,
            text_shown: false,
            hook_gates: parking_lot::Mutex::new(HashSet::new()),
            definition_changed: None,
        };
        eng.messages = messages;
        eng.sync_ctx();
        eng
    }

    /// Take the run, load its checkpoint and decide how to continue (see `Runner::recover`).
    pub(super) async fn new_recover(runner: Runner, root: Agent, run_id: &str, opts: RecoverOptions, tx: UnboundedSender<RunEvent>) -> Result<(Engine, RecoverPlan)> {
        let store: Arc<dyn CheckpointStore> = opts
            .store
            .clone()
            .or_else(|| runner.inner.checkpoint_store.clone())
            .ok_or_else(|| NexuraError::RunRecovery("recover() needs a checkpoint store: configure RunnerBuilder::checkpoint_store or RecoverOptions::store.".into()))?;
        if store.execution_store().is_none() {
            return Err(NexuraError::RunRecovery(
                "recover() needs a journal-capable checkpoint store (e.g. SqliteCheckpointStore): without a journal nothing proves which tool calls ran.".into(),
            ));
        }
        let ttl = opts.lease_ttl.unwrap_or(runner.inner.lease_ttl);
        if ttl.is_zero() {
            return Err(NexuraError::Validation("lease_ttl must be positive.".into()));
        }
        if opts.config.timeout.is_some_and(|d| d.is_zero()) {
            return Err(NexuraError::Validation("timeout must be a positive number and finite, got 0".into()));
        }
        let no_checkpoint = || NexuraError::RunRecovery(format!("No checkpoint found for run '{run_id}'."));
        let Some((_, raw)) = store.load(run_id).await? else { return Err(no_checkpoint()) };
        let first = decode_checkpoint(run_id, &raw)?;
        let stop = opts.config.exec.cancel.child_token();
        let journal = AgentJournal::open(store.clone(), run_id, ttl, stop.clone())?.expect("journal-capable store checked above");
        // a run started under a budget scope continues only under a budget: refused before the takeover writes anything
        let stored = journal.peek().await?;
        let budget_warning = super::budget::check_budget_scope(&runner.inner, run_id, stored.as_ref().map(|s| &s.run.state))?;
        let owner = new_lease_owner();
        if !journal.takeover(&owner, &root.definition_digest()?, &root.name(), Some(first.interruption.turn)).await? {
            return Err(busy(run_id));
        }
        let built = Self::recover_claimed(runner, root, run_id, &opts, store, journal.clone(), &owner, stop, tx, budget_warning).await;
        if built.is_err() {
            journal.close().await;
        }
        built
    }

    #[allow(clippy::too_many_arguments)]
    async fn recover_claimed(
        runner: Runner,
        root: Agent,
        run_id: &str,
        opts: &RecoverOptions,
        store: Arc<dyn CheckpointStore>,
        journal: Arc<AgentJournal>,
        owner: &str,
        stop: tokio_util::sync::CancellationToken,
        tx: UnboundedSender<RunEvent>,
        budget_warning: Option<Value>,
    ) -> Result<(Engine, RecoverPlan)> {
        // the checkpoint may have moved between the first read and the claim: read it again
        let Some((_, raw)) = store.load(run_id).await? else {
            return Err(NexuraError::RunRecovery(format!("No checkpoint found for run '{run_id}'.")));
        };
        let decoded = decode_checkpoint(run_id, &raw)?;
        let status = journal.status().await;
        if status.is_terminal() && decoded.phase != "completed" {
            let _ = store.delete_fenced(run_id, Some(owner)).await;
            return Err(NexuraError::RunRecovery(format!(
                "Run '{run_id}' has already {}; only its lost cleanup could be finished, and its checkpoint is not a completed one.",
                status.as_str()
            )));
        }
        let intr = decoded.interruption;
        if intr.agent_name != root.name() {
            return Err(NexuraError::RunRecovery(format!("Checkpoint of run '{run_id}' belongs to agent '{}', not '{}'.", intr.agent_name, root.name())));
        }
        let active = resolve_active_agent(&root, &intr).map_err(|e| NexuraError::RunRecovery(e.to_string()))?;
        if let Some((id, _)) = intr.tool_scopes.iter().next() {
            return Err(NexuraError::RunRecovery(format!("Checkpoint of run '{run_id}' carries a target scope for call '{id}'; scoped tools are not supported, so it cannot be recovered.")));
        }
        let mut state = DurableState::new(Some(store));
        state.journal = Some(journal.clone());
        state.on_uncertain = opts.on_uncertain;
        state.budget_warning = budget_warning;
        let messages = intr.messages.clone();
        let current = root.definition_digest()?;
        let mut eng = Engine::rebuild(runner, root, active, &intr, messages, &opts.config, tx, state, Some(stop));
        eng.definition_changed = journal.stored_digest().await.filter(|d| *d != current).map(|d| (d, current));
        // the reservations the dead owner left open end before any step runs (a failure stops the recovery)
        eng.settle_takeover(if decoded.phase == "completed" { "terminal" } else { "takeover" }).await?;
        eng.heal_journal().await?;
        let (idx, remaining) = unanswered(&eng.messages);
        if let (Some(idx), "tools_pending") = (idx, decoded.phase.as_str()) {
            eng.durable.recovered_batch = eng.answered_entries(idx);
        }
        // A resume claimed this approval and stopped before dispatching under it: its recorded
        // decisions continue the run (or, once expired, the same calls are asked for again).
        let unused_claim = match (decoded.phase.as_str(), journal.held().await) {
            ("paused", true) => journal.unused_claim(&intr.interruption_id).await,
            _ => None,
        };
        let plan = match decoded.phase.as_str() {
            _ if unused_claim.is_some() => eng.claim_plan(&intr, unused_claim.as_ref().unwrap_or(&Value::Null)).await?,
            "completed" => {
                let text = decoded.final_text.unwrap_or_else(|| eng.messages.last().map(|m| m.text().to_string()).unwrap_or_default());
                RecoverPlan::Replay(text)
            }
            "model_next" => RecoverPlan::Continue(None),
            "tools_pending" => {
                let mut batch = Self::plain_batch(remaining);
                eng.claimed_outcomes(&mut batch).await;
                RecoverPlan::Continue(Some(Box::new(batch)))
            }
            _ => {
                // paused: continue only when every in-doubt call was resolved through the journal
                let resolved = intr.reason.as_deref() == Some("outcome_unknown_after_crash") && !intr.pending.is_empty() && eng.all_effects_resolved(&intr.pending).await;
                if resolved {
                    RecoverPlan::Continue(Some(Box::new(Self::plain_batch(remaining))))
                } else {
                    RecoverPlan::Paused(Box::new(intr))
                }
            }
        };
        journal.start_heartbeat().await;
        Ok((eng, plan))
    }

    /// Continue (or ask again) from an approval claim a stopped resume recorded.
    async fn claim_plan(&mut self, intr: &RunInterruption, claim: &Value) -> Result<RecoverPlan> {
        let Some(journal) = self.durable.journal.clone() else { return Ok(RecoverPlan::Paused(Box::new(intr.clone()))) };
        let approval_id = intr.interruption_id.clone();
        // spend the old approval best effort (the stopped resume may already have)
        let payload = intr.canonical_payload()?;
        let reconsume = |this: &Self| {
            let store = this.runner.inner.approval_store.clone();
            let (id, payload) = (approval_id.clone(), payload.clone());
            async move {
                if let Some(store) = store {
                    let _ = store.consume_approval(&id, &payload).await;
                }
            }
        };
        reconsume(self).await;
        let expired = !claim.get("expires_at").and_then(Value::as_f64).is_some_and(|e| e > crate::events::now_secs());
        if expired {
            journal.state_set("approval_claim", Value::Null).await;
            return Ok(RecoverPlan::Repause(Box::new(intr.clone())));
        }
        let digests = intr.pending_digests()?;
        let mut approve = std::collections::BTreeMap::new();
        for (id, item) in claim.get("approve").and_then(Value::as_object).into_iter().flatten() {
            let digest = item.get("digest").and_then(Value::as_str).map(str::to_string).or_else(|| digests.get(id).cloned());
            let edit = item.get("arguments").filter(|a| !a.is_null()).cloned();
            approve.insert(id.clone(), match (edit, digest) {
                (Some(arguments), digest) => Approval::With { arguments, digest },
                (None, Some(d)) => Approval::Digest(d),
                (None, None) => return Err(NexuraError::RunRecovery(format!("The approval claim of run '{}' names call '{id}' without a digest.", self.run_id))),
            });
        }
        let string_map = |key: &str| -> std::collections::BTreeMap<String, String> {
            claim.get(key).and_then(Value::as_object).into_iter().flatten().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string())).collect()
        };
        let decisions = Decisions {
            approve: if approve.is_empty() { ApproveSpec::None } else { ApproveSpec::Map(approve) },
            reject: string_map("reject"),
            answers: string_map("answers"),
            actor: claim.get("actor").and_then(Value::as_str).map(str::to_string),
            outcomes: claim_outcomes(claim),
        };
        // the interruption comes from the runner's own checkpoint store: trusted storage
        let resolved = resolve_decisions(intr, &decisions, true, &self.agent).map_err(|e| NexuraError::RunRecovery(e.to_string()))?;
        let remaining = unanswered(&resolved.messages).1;
        let batch = ResumeBatch {
            calls: remaining,
            decisions: EngineDecisions {
                approved: resolved.approved.keys().cloned().collect(),
                rejected: decisions.reject.clone().into_iter().collect(),
                answers: decisions.answers.clone().into_iter().collect(),
                heal: HashMap::new(),
                approval_id: Some(approval_id),
            },
            outcomes: decisions.outcomes.clone().into_iter().collect(),
            actor: decisions.actor.clone().unwrap_or_else(|| "sdk:recover".into()),
            unknown: resolved.unknown,
        };
        self.messages = resolved.messages;
        self.sync_ctx();
        Ok(RecoverPlan::Continue(Some(Box::new(batch))))
    }

    /// Recovery of a checkpointed batch after a claim: a resolution the claim recorded for a
    /// dispatched call applies (the claim's rejections, answers and approvals are applied by
    /// `settle` for calls that were never dispatched).
    async fn claimed_outcomes(&self, batch: &mut ResumeBatch) {
        let Some(j) = &self.durable.journal else { return };
        let Some(claim) = j.approval_claim().await else { return };
        if claim.get("turn").and_then(Value::as_u64).is_some_and(|t| t != u64::from(self.turn)) {
            return;
        }
        let outcomes = claim_outcomes(&claim);
        for call in &batch.calls {
            let Some(outcome) = outcomes.get(&call.id) else { continue };
            let (_, key, step) = j.latest(self.turn, &call.id).await;
            if step.is_some_and(|s| s.intent.is_some()) && j.effect_of(&key).await.is_none_or(|e| e.status != EffectStatus::Resolved) {
                batch.outcomes.insert(call.id.clone(), outcome.clone());
            }
        }
    }

    /// Results of the newest tool-call message that are already in the transcript.
    fn answered_entries(&self, call_idx: usize) -> Vec<super::engine::BatchEntry> {
        let calls = &self.messages[call_idx].tool_calls;
        self.messages[call_idx + 1..]
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| {
                let name = m.name.clone().or_else(|| calls.iter().find(|c| Some(&c.id) == m.tool_call_id.as_ref()).map(|c| c.name.clone())).unwrap_or_default();
                let text = m.text().to_string();
                let ok = !m.is_error && text != UNKNOWN_RESULT && !super::engine::FAILED_PREFIXES.iter().any(|f| text.starts_with(f));
                super::engine::BatchEntry { name, text, ok }
            })
            .collect()
    }

    fn plain_batch(calls: Vec<ToolCall>) -> ResumeBatch {
        ResumeBatch { calls, decisions: EngineDecisions::default(), outcomes: Default::default(), actor: "sdk:recover".into(), unknown: false }
    }

    async fn all_effects_resolved(&self, pending: &[ToolCall]) -> bool {
        let Some(j) = &self.durable.journal else { return false };
        for c in pending {
            let (_, key, step) = j.latest(self.turn, &c.id).await;
            if step.is_none_or(|s| s.intent.is_none()) || j.effect_of(&key).await.is_none_or(|e| e.status != EffectStatus::Resolved) {
                return false;
            }
        }
        true
    }

    /// A call whose result is in the transcript but whose effect is still pending (the crash hit
    /// between the checkpoint and the outcome commit) gets its outcome recorded.
    async fn heal_journal(&self) -> Result<()> {
        let Some(j) = &self.durable.journal else { return Ok(()) };
        if !j.held().await {
            return Ok(());
        }
        let (Some(idx), _) = unanswered(&self.messages) else { return Ok(()) };
        for m in &self.messages[idx + 1..] {
            let (Role::Tool, Some(id)) = (m.role, m.tool_call_id.as_deref()) else { continue };
            let (_, key, step) = j.latest(self.turn, id).await;
            if step.is_some_and(|s| s.intent.is_some() && s.outcome.is_none()) && j.effect_of(&key).await.is_none_or(|e| e.status == EffectStatus::Pending) {
                j.record_outcome(&key, m.text(), false).await?;
            }
        }
        Ok(())
    }

    pub(super) async fn run_recovery(&mut self, plan: RecoverPlan) -> R<super::RunResult> {
        match plan {
            RecoverPlan::Replay(text) => self.replay_completed(text).await,
            RecoverPlan::Repause(i) => {
                self.reason = i.reason.clone();
                let mut keys = Vec::new();
                if let Some(j) = &self.durable.journal {
                    for c in &i.pending {
                        let (_, k, s) = j.latest(self.turn, &c.id).await;
                        if s.is_some_and(|s| s.intent.is_some()) {
                            keys.push(k);
                        }
                    }
                    for c in &i.pending {
                        if !i.question_ids.contains(&c.id) {
                            j.record_hook_gate(&call_step_key(self.turn, &c.id, 1)).await;
                        }
                    }
                }
                match self.pause_with(i.pending.clone(), keys).await? {
                    Step::Done(r) => Ok(*r),
                    Step::Continue => self.run_loop(None).await,
                }
            }
            RecoverPlan::Paused(mut i) => {
                // the interruption comes from the runner's own checkpoint store: trusted storage
                i.trusted_payload = crate::interruption::Provenance(Some(i.canonical_payload()?));
                if let Some(j) = &self.durable.journal {
                    if j.held().await {
                        // a hook that gated these calls may be gone: the gate is recorded with the run
                        for c in &i.pending {
                            if !i.question_ids.contains(&c.id) {
                                j.record_hook_gate(&call_step_key(self.turn, &c.id, 1)).await;
                            }
                        }
                        // the pause was checkpointed but not journaled: write it now
                        let mut keys = Vec::new();
                        for c in &i.pending {
                            let (_, k, s) = j.latest(self.turn, &c.id).await;
                            if s.is_some_and(|s| s.intent.is_some()) {
                                keys.push(k);
                            }
                        }
                        if j.status().await != crate::durable::ExecutionStatus::Paused {
                            j.pause(i.pause_reason(), &keys).await?;
                        }
                    }
                }
                self.emit(
                    RunEventType::RunPaused,
                    crate::data! {
                        "pending" => i.pending.iter().map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments})).collect::<Vec<_>>(),
                        "interruption" => i.to_value()?,
                        "last_agent" => self.agent.name(),
                        "agent_path" => self.path.clone(),
                    },
                );
                Ok(self.make_result(RunStatus::Paused, String::new(), Value::Null, Some(*i)))
            }
            RecoverPlan::Continue(None) => {
                if let Some(j) = &self.durable.journal {
                    j.ensure_running().await?;
                }
                self.run_loop(None).await
            }
            RecoverPlan::Continue(Some(batch)) => self.run_resumed(Some(*batch)).await,
        }
    }

    /// Run a resumed or recovered batch. With a journal, human outcomes are applied and every
    /// unanswered call is settled first (a resumed run may carry calls the pause did not list).
    pub(super) async fn run_resumed(&mut self, batch: Option<ResumeBatch>) -> R<super::RunResult> {
        let Some(mut b) = batch else { return self.run_loop(None).await };
        if self.durable.journal.is_some() {
            if let Some(j) = &self.durable.journal {
                j.ensure_running().await?;
            }
            self.apply_outcomes(&mut b).await?;
            let settled = self.settle(&b.calls, &mut b.decisions).await?;
            match self.act_on_settle(settled, b).await? {
                Next::Paused(step) => match *step {
                    Step::Done(r) => return Ok(*r),
                    Step::Continue => return self.run_loop(None).await,
                },
                Next::Go(b) => return self.run_loop(Some(*b)).await,
            }
        }
        self.run_loop(Some(b)).await
    }

    fn call_ctx(&self, call: &ToolCall, tool: &AgentTool, key: &str) -> RunContext {
        self.ctx.for_tool(&call.id, &call.name, 0, key.to_string(), self.messages.clone(), Some(tool.info()))
    }

    /// Decide for every unanswered call whether it is safe to run (or already answered) or may
    /// have executed before the crash.
    pub(super) async fn settle(&mut self, calls: &[ToolCall], dec: &mut EngineDecisions) -> R<Settled> {
        let mut out = Settled::default();
        for call in calls {
            if dec.answers.contains_key(&call.id) || dec.rejected.contains_key(&call.id) || self.callable_handoff(&call.name).is_some() {
                continue;
            }
            let Some(tool) = self.callable_tool(&call.name) else { continue };
            let mut class = tool.effect();
            let mut key: Option<String> = None;
            let mut intent: Option<StepIntent> = None;
            if let Some(j) = self.durable.journal.clone() {
                let (_, k, step) = j.latest(self.turn, &call.id).await;
                match step.as_ref().and_then(|s| s.intent.clone()) {
                    None => {
                        if !j.unjournaled_dispatch_possible(self.turn).await {
                            // Nothing was dispatched: the decisions the approval claim recorded
                            // hold (a rejection or answer stays, an approved call runs under that
                            // approval, or is asked again once it expired); any other gated call
                            // is asked again.
                            self.decide_undispatched(&j, call, &tool, dec, &mut out).await;
                            continue;
                        }
                        key = Some(j.dispatch_key(self.turn, &call.id).await);
                    }
                    Some(i) => {
                        if let Some(o) = step.as_ref().and_then(|s| s.outcome.as_ref()) {
                            dec.answers.insert(call.id.clone(), result_text(&o.output));
                            continue;
                        }
                        if let Some(rec) = j.effect_of(&k).await {
                            match rec.status {
                                EffectStatus::Resolved => match rec.resolution {
                                    Some(EffectResolution::Confirmed) => {
                                        dec.answers.insert(call.id.clone(), result_text(&rec.result));
                                        dec.heal.insert(call.id.clone(), k);
                                    }
                                    Some(EffectResolution::Failed) => {
                                        return Err(NexuraError::ToolExecution {
                                            tool: call.name.clone(),
                                            message: format!("tool call '{}' was resolved as failed: {}", call.id, result_text(&rec.result)),
                                        }
                                        .into());
                                    }
                                    _ => {
                                        // not applied: sent again as a new attempt, after a fresh approval when gated
                                        if self.needs_approval(&tool, call).await && !dec.approved.contains(&call.id) {
                                            out.reapprove.push(call.clone());
                                        }
                                    }
                                },
                                EffectStatus::Confirmed => {
                                    dec.answers.insert(call.id.clone(), result_text(&rec.result));
                                    dec.heal.insert(call.id.clone(), k);
                                }
                                _ => {
                                    class = stricter(i.effect_class, tool.effect());
                                    key = Some(k);
                                    intent = Some(i);
                                }
                            }
                            if intent.is_none() {
                                continue;
                            }
                        } else {
                            class = stricter(i.effect_class, tool.effect());
                            key = Some(k);
                            intent = Some(i);
                        }
                    }
                }
            }
            match class {
                ToolEffect::Pure | ToolEffect::Idempotent => continue, // run again with the same idempotency key
                ToolEffect::Reconcilable => {
                    let intent = intent.unwrap_or_else(|| self.synth_intent(call, &tool, key.as_deref()));
                    let ctx = self.call_ctx(call, &tool, &intent.idempotency_key);
                    match tool.reconcile(&ctx, &intent).await {
                        ReconcileResult::Applied { result } => {
                            dec.answers.insert(call.id.clone(), result_text(&result));
                            if let Some(k) = key {
                                dec.heal.insert(call.id.clone(), k);
                            }
                            continue;
                        }
                        ReconcileResult::NotApplied => {
                            if self.needs_approval(&tool, call).await && !dec.approved.contains(&call.id) {
                                out.reapprove.push(call.clone());
                            }
                            continue;
                        }
                        ReconcileResult::Unknown => {}
                    }
                }
                ToolEffect::NonIdempotent => {}
            }
            out.in_doubt.push((call.clone(), key));
        }
        Ok(out)
    }

    /// A call that was never dispatched: what the approval claim of this turn says about it.
    async fn decide_undispatched(&self, j: &AgentJournal, call: &ToolCall, tool: &AgentTool, dec: &mut EngineDecisions, out: &mut Settled) {
        let gated = self.needs_approval(tool, call).await;
        let claim = j.approval_claim().await.filter(|c| c.get("turn").and_then(Value::as_u64).is_none_or(|t| t == u64::from(self.turn)));
        if let Some(claim) = claim {
            if let Some(reason) = claim.get("reject").and_then(|r| r.get(&call.id)).and_then(Value::as_str) {
                dec.rejected.insert(call.id.clone(), reason.to_string());
                return;
            }
            if let Some(answer) = claim.get("answers").and_then(|r| r.get(&call.id)).and_then(Value::as_str) {
                dec.answers.insert(call.id.clone(), answer.to_string());
                return;
            }
            let claim_id = claim.get("approval_id").and_then(Value::as_str);
            if let (true, Some(id)) = (claim.get("approve").and_then(|a| a.get(&call.id)).is_some(), claim_id) {
                let expired = !claim.get("expires_at").and_then(Value::as_f64).is_some_and(|e| e > crate::events::now_secs());
                if expired && gated {
                    out.reapprove.push(call.clone());
                } else {
                    dec.approved.insert(call.id.clone());
                    dec.approval_id = Some(id.to_string());
                }
                return;
            }
        }
        if gated && !dec.approved.contains(&call.id) {
            out.reapprove.push(call.clone());
        }
    }

    fn synth_intent(&self, call: &ToolCall, tool: &AgentTool, key: Option<&str>) -> StepIntent {
        let step_key = key.map(str::to_string).unwrap_or_else(|| crate::durable::call_step_key(self.turn, &call.id, 1));
        let ws = self.durable.journal.as_ref().map(|j| j.workspace_id().to_string()).unwrap_or_else(|| DEFAULT_WORKSPACE.to_string());
        StepIntent::new(
            step_key.clone(),
            RunInterruption::action_digest(call, None).unwrap_or_default(),
            idempotency_key_for(&ws, &self.run_id, &step_key),
            tool.effect(),
        )
    }

    /// Act on what `settle` found: pause, fail, tell the model, or go on and run the batch.
    pub(super) async fn act_on_settle(&mut self, settled: Settled, batch: ResumeBatch) -> R<Next> {
        let mut batch = batch;
        if !settled.in_doubt.is_empty() {
            let keys: Vec<String> = settled.in_doubt.iter().filter_map(|(_, k)| k.clone()).collect();
            match self.durable.on_uncertain {
                OnUncertain::Pause => {
                    self.reason = Some("outcome_unknown_after_crash".into());
                    let pending = settled.in_doubt.iter().map(|(c, _)| c.clone()).collect();
                    return Ok(Next::Paused(Box::new(self.pause_with(pending, keys).await?)));
                }
                OnUncertain::Fail => {
                    if let Some(j) = &self.durable.journal {
                        j.mark_indeterminate(&keys).await?;
                    }
                    self.durable.keep_on_fail = true;
                    let list: Vec<String> = settled.in_doubt.iter().map(|(c, _)| format!("{}({})", c.name, c.id)).collect();
                    return Err(NexuraError::RunRecovery(format!(
                        "Run '{}' stopped while these tool calls may have executed: {}. Their outcome is unknown.",
                        self.run_id,
                        list.join(", ")
                    ))
                    .into());
                }
                OnUncertain::TellModel => {
                    if let Some(j) = &self.durable.journal {
                        j.mark_indeterminate(&keys).await?;
                    }
                    for (c, _) in &settled.in_doubt {
                        batch.decisions.answers.insert(c.id.clone(), UNKNOWN_RESULT.to_string());
                    }
                }
            }
        }
        if !settled.reapprove.is_empty() {
            self.reason = Some("effect_not_applied".into());
            return Ok(Next::Paused(Box::new(self.pause_with(settled.reapprove, Vec::new()).await?)));
        }
        Ok(Next::Go(Box::new(batch)))
    }

    /// Record the outcomes a person gave for in-doubt calls (and "approve" = send again) in the
    /// journal and turn them into decisions for the batch.
    pub(super) async fn apply_outcomes(&mut self, b: &mut ResumeBatch) -> R<()> {
        let mut failed: Vec<(ToolCall, ResolvedOutcome)> = Vec::new();
        let calls = b.calls.clone();
        for call in &calls {
            let mut outcome = b.outcomes.get(&call.id).cloned();
            if outcome.is_none() && b.unknown && b.decisions.approved.contains(&call.id) {
                outcome = Some(ResolvedOutcome::not_applied()); // approved: sent again now
            }
            let Some(outcome) = outcome else { continue };
            let text = (outcome.resolution == EffectResolution::Confirmed).then(|| result_text(&outcome.result));
            let mut step_key = None;
            if let Some(j) = self.durable.journal.clone() {
                let (_, k, step) = j.latest(self.turn, &call.id).await;
                if step.is_some_and(|s| s.intent.is_some()) {
                    let result = match &text {
                        Some(t) => json!(t),
                        None if outcome.reason.is_empty() => Value::Null,
                        None => json!(outcome.reason),
                    };
                    j.resolve(&k, outcome.resolution, &b.actor, result).await?;
                    step_key = Some(k);
                }
            }
            match outcome.resolution {
                EffectResolution::Confirmed => {
                    b.decisions.answers.insert(call.id.clone(), text.unwrap_or_default());
                    if let Some(k) = step_key {
                        b.decisions.heal.insert(call.id.clone(), k);
                    }
                }
                EffectResolution::Failed => failed.push((call.clone(), outcome)),
                EffectResolution::NotApplied => {}
            }
        }
        if let Some((call, outcome)) = failed.into_iter().next() {
            let why = if outcome.reason.is_empty() { String::new() } else { format!(": {}", outcome.reason) };
            return Err(NexuraError::ToolExecution { tool: call.name.clone(), message: format!("tool call '{}' was resolved as failed{why}", call.id) }.into());
        }
        Ok(())
    }

    /// Replay the end of a run whose `completed` checkpoint survived the crash: final output and
    /// end hooks (at least once), delete the checkpoint, then `run_completed`.
    async fn replay_completed(&mut self, final_text: String) -> R<super::RunResult> {
        let agent = self.agent.clone();
        let output = self.parse_output(&agent, &final_text, false).unwrap_or_else(|_| Value::String(final_text.clone()));
        self.emit(RunEventType::FinalOutput, crate::data! {"output" => final_text.clone()});
        if let Some(store) = &self.durable.store {
            let owner = self.durable.journal.as_ref().and_then(|j| j.owner());
            if let Err(e) = store.delete_fenced(&self.run_id, owner.as_deref()).await {
                if is_any_lease_lost(&e) {
                    return Err(e.into());
                }
            }
        }
        self.extract_memory(&final_text).await;
        let hooks = self.hooks.clone();
        self.sync_ctx();
        self.bounded(hooks.on_agent_end(&self.ctx, &agent, Some(&output))).await?;
        self.bounded(hooks.on_run_end(&self.ctx, &output)).await?;
        self.flush_custom();
        let mut data = self.common_end_data();
        data.insert("output".into(), final_text.clone().into());
        data.insert("output_value".into(), output.clone());
        self.emit(RunEventType::RunCompleted, data);
        Ok(self.make_result(RunStatus::Completed, final_text, output, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::ToolCall;

    #[test]
    fn unanswered_finds_calls_without_results() {
        let calls = vec![ToolCall::new("a", "t", json!({})), ToolCall::new("b", "t", json!({})), ToolCall::new("c", "t", json!({}))];
        let mut msgs = vec![Message::user("hi"), Message::assistant_tool_calls(None, calls)];
        assert_eq!(unanswered(&msgs).1.len(), 3);
        msgs.push(Message::tool(&nexura_core::ToolResult { tool_call_id: "b".into(), name: "t".into(), content: "r".into(), is_error: false }));
        let (idx, rest) = unanswered(&msgs);
        assert_eq!(idx, Some(1));
        assert_eq!(rest.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), vec!["a", "c"]);
        assert_eq!(unanswered(&[Message::user("x")]), (None, vec![]));
    }

    #[test]
    fn stricter_never_loosens() {
        assert_eq!(stricter(ToolEffect::NonIdempotent, ToolEffect::Pure), ToolEffect::NonIdempotent);
        assert_eq!(stricter(ToolEffect::Pure, ToolEffect::Reconcilable), ToolEffect::Reconcilable);
        assert_eq!(stricter(ToolEffect::Idempotent, ToolEffect::Idempotent), ToolEffect::Idempotent);
    }

    #[test]
    fn result_text_forms() {
        assert_eq!(result_text(&json!("x")), "x");
        assert_eq!(result_text(&Value::Null), "");
        assert_eq!(result_text(&json!({"a": 1})), r#"{"a":1}"#);
    }
}
