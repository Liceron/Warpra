//! Resume of a paused run: every validation check of spec section 5.8.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use nexura_core::{Message, NexuraError, Result, ToolCall};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use super::engine::{DurableState, Engine, EngineDecisions, ResumeBatch};
use super::recover;
use super::{RunConfig, Runner};
use crate::agent::Agent;
use crate::durable::{new_lease_owner, AgentJournal};
use crate::durable::check_unclaimed;
use crate::events::RunEvent;
use crate::interruption::{Approval, ApproveSpec, Decisions, RunInterruption};

fn deny(msg: impl Into<String>) -> NexuraError {
    NexuraError::ApprovalDecision(msg.into())
}

/// Follow `agent_path` through handoffs (fallback: breadth-first search by name).
pub(super) fn resolve_active_agent(root: &Agent, i: &RunInterruption) -> Result<Agent> {
    let target = i.active_agent.clone().unwrap_or_else(|| root.name());
    if target == root.name() {
        return Ok(root.clone());
    }
    let mut current = root.clone();
    let mut ok = i.agent_path.first().map(|n| *n == root.name()).unwrap_or(false);
    if ok {
        for name in i.agent_path.iter().skip(1) {
            match current.handoffs().into_iter().find(|h| h.agent.name() == *name) {
                Some(h) => current = h.agent,
                None => {
                    ok = false;
                    break;
                }
            }
        }
    }
    if ok && current.name() == target {
        return Ok(current);
    }
    let mut seen = HashSet::new();
    let mut queue = vec![root.clone()];
    while !queue.is_empty() {
        let a = queue.remove(0);
        if a.name() == target {
            return Ok(a);
        }
        if seen.insert(a.name()) {
            queue.extend(a.handoffs().into_iter().map(|h| h.agent));
        }
    }
    Err(deny(format!("Agent '{target}' of the interruption is not reachable from agent '{}'.", root.name())))
}

/// The outcome of checking a set of decisions against an interruption.
pub(super) struct Resolved {
    /// Approved call ids with their edited arguments, if any.
    pub approved: BTreeMap<String, Option<Value>>,
    /// The transcript to continue with (approved edits applied).
    pub messages: Vec<Message>,
    /// The interruption waits for outcomes of calls whose result is unknown after a crash.
    pub unknown: bool,
}

/// Checks 6 to 10 of the resume: action digests, the approve spec, outcomes, exactly one decision
/// per pending call, the transcript and edited arguments. `authenticated` says whether the
/// interruption itself is trusted (signed, stored, or read from the runner's own checkpoint store).
pub(super) fn resolve_decisions(intr: &RunInterruption, decisions: &Decisions, authenticated: bool, active: &Agent) -> Result<Resolved> {
    // 6. action digests
        let digests = intr.pending_digests()?;
        if !intr.action_digests.is_empty() && intr.action_digests != digests {
            return Err(deny("Interruption action digest differs from the pending action; the arguments changed after review."));
        }

        // 7. resolve the approve spec
        let pending_ids: BTreeSet<String> = intr.pending.iter().map(|c| c.id.clone()).collect();
        let question_ids: BTreeSet<String> = intr.question_ids.iter().cloned().collect();
        let mut approved: BTreeMap<String, Option<Value>> = BTreeMap::new(); // id -> edited arguments
        match &decisions.approve {
            ApproveSpec::None => {}
            ApproveSpec::All => {
                if !authenticated {
                    return Err(deny("approve=True requires a signed/stored interruption; pass reviewed digests."));
                }
                for id in &pending_ids {
                    if !decisions.reject.contains_key(id) && !question_ids.contains(id) && !decisions.answers.contains_key(id) && !decisions.outcomes.contains_key(id) {
                        approved.insert(id.clone(), None);
                    }
                }
            }
            ApproveSpec::Ids(ids) => {
                if !authenticated {
                    return Err(deny("Pass approve={call_id: reviewed_digest}, or use a signed/stored interruption."));
                }
                for id in ids {
                    approved.insert(id.clone(), None);
                }
            }
            ApproveSpec::Map(map) => {
                for (id, a) in map {
                    match a {
                        Approval::Digest(d) => {
                            if digests.get(id) != Some(d) {
                                return Err(deny(format!("Approval for '{id}' does not match the pending action; the arguments changed after review.")));
                            }
                            approved.insert(id.clone(), None);
                        }
                        Approval::With { arguments, digest } => {
                            match digest {
                                Some(d) if digests.get(id) != Some(d) => {
                                    return Err(deny(format!("Approval for '{id}' does not match the pending action; the arguments changed after review.")));
                                }
                                None if !authenticated => {
                                    return Err(deny(format!(
                                        "Approval for '{id}' needs the reviewed digest unless the interruption is signed or stored."
                                    )));
                                }
                                _ => {}
                            }
                            approved.insert(id.clone(), Some(arguments.clone()));
                        }
                    }
                }
            }
        }

        // 7b. outcomes resolve calls whose outcome is unknown after a crash
        let unknown = intr.reason.as_deref() == Some("outcome_unknown_after_crash");
        // crash-recovery pauses may hold results of earlier calls of the batch
        let recovery_pause = unknown || intr.reason.as_deref() == Some("effect_not_applied");
        if !decisions.outcomes.is_empty() {
            if !unknown {
                return Err(deny("outcomes resolve calls whose outcome is unknown after a crash; this interruption is waiting for approval."));
            }
            if !authenticated {
                return Err(deny("outcomes require a signed/stored interruption (or one read from the runner's own checkpoint store)."));
            }
            for id in decisions.outcomes.keys() {
                if question_ids.contains(id) {
                    return Err(deny(format!("'{id}' is an ask_user question; answer it or reject it.")));
                }
            }
        }

        // 8. exactly one decision per pending call
        for id in decisions.answers.keys() {
            if !question_ids.contains(id) {
                return Err(deny(format!("Answers are only accepted for ask_user questions; '{id}' is not one.")));
            }
        }
        for id in approved.keys() {
            if question_ids.contains(id) {
                return Err(deny(format!("'{id}' is an ask_user question; answer it or reject it.")));
            }
        }
        let mut decided: Vec<String> = Vec::new();
        let mut count: HashMap<&String, u32> = HashMap::new();
        for id in approved.keys().chain(decisions.reject.keys()).chain(decisions.answers.keys()).chain(decisions.outcomes.keys()) {
            *count.entry(id).or_insert(0) += 1;
            decided.push(id.clone());
        }
        let exact = count.values().all(|n| *n == 1) && decided.iter().all(|d| pending_ids.contains(d)) && pending_ids.iter().all(|p| count.contains_key(p));
        if !exact {
            decided.sort();
            let pending: Vec<&String> = pending_ids.iter().collect();
            return Err(deny(format!("Approve, reject or answer every pending tool call exactly once. Pending: {pending:?}; decided: {decided:?}.")));
        }

        // 9. transcript checks
        let mut messages = intr.messages.clone();
        // An approval pause ends with the assistant message; a crash-recovery pause may already
        // hold results of earlier calls of the batch, which stay answered.
        let call_msg_idx = match recover::unanswered(&messages) {
            (Some(idx), remaining) if !remaining.is_empty() && (idx == messages.len() - 1 || recovery_pause) => idx,
            _ => return Err(deny("Interruption transcript does not end with tool calls.")),
        };
        for p in &intr.pending {
            match messages[call_msg_idx].tool_calls.iter().find(|c| c.id == p.id) {
                Some(c) if c.name == p.name && c.arguments == p.arguments => {}
                _ => return Err(deny("Interruption action digest differs from the pending action; the arguments changed after review.")),
            }
        }

        // 10. edits
        for (id, edit) in approved.iter().filter_map(|(i, e)| e.as_ref().map(|e| (i, e))) {
            let call = intr.pending.iter().find(|c| c.id == *id).cloned().ok_or_else(|| deny(format!("Unknown pending call '{id}'.")))?;
            if !edit.is_object() {
                return Err(deny(format!("Edited arguments for '{id}' must be a JSON object.")));
            }
            let tool = active
                .tool_named(&call.name)
                .ok_or_else(|| deny(format!("Tool '{}' is no longer offered by agent '{}'.", call.name, active.name())))?;
            tool.validate_edit(edit).map_err(|m| deny(format!("Edited arguments for '{id}' do not fit tool '{}': {m}", call.name)))?;
            if let Some(c) = messages[call_msg_idx].tool_calls.iter_mut().find(|c| c.id == *id) {
                c.arguments = edit.clone();
                c.raw_arguments = None;
            }
        }

    Ok(Resolved { approved, messages, unknown })
}

/// The decisions of a resume as recorded in the run's journal before the approval is consumed:
/// `{approval_id, turn, expires_at, approve: {id: {digest, arguments}}, reject, answers, outcomes, actor}`.
fn build_claim(intr: &RunInterruption, digests: &BTreeMap<String, String>, approved: &BTreeMap<String, Option<Value>>, decisions: &Decisions, actor: &str) -> Value {
    let approve: serde_json::Map<String, Value> = approved
        .iter()
        .map(|(id, edit)| (id.clone(), serde_json::json!({"digest": digests.get(id), "arguments": edit})))
        .collect();
    let outcomes: serde_json::Map<String, Value> = decisions
        .outcomes
        .iter()
        .map(|(id, o)| (id.clone(), serde_json::json!({"result": o.result, "resolution": o.resolution.as_str(), "reason": o.reason})))
        .collect();
    serde_json::json!({
        "approval_id": intr.interruption_id,
        "turn": intr.turn,
        "expires_at": intr.expires_at,
        "approve": approve,
        "reject": decisions.reject,
        "answers": decisions.answers,
        "outcomes": outcomes,
        "actor": actor,
    })
}

impl Engine {
    pub(super) async fn new_resume(
        runner: Runner,
        root: Agent,
        interruption: RunInterruption,
        decisions: Decisions,
        cfg: RunConfig,
        tx: UnboundedSender<RunEvent>,
    ) -> Result<(Self, ResumeBatch)> {
        let intr = interruption;
        if let Some(d) = cfg.timeout {
            if d.is_zero() {
                return Err(NexuraError::Validation("timeout must be a positive number and finite, got 0".into()));
            }
        }
        if intr.agent_name != root.name() {
            return Err(deny(format!("Interruption belongs to agent '{}', not '{}'.", intr.agent_name, root.name())));
        }
        let active = resolve_active_agent(&root, &intr)?;
        let inner = runner.inner.clone();

        // 4. expiry and authentication
        intr.check_expiry()?;
        let payload = intr.canonical_payload()?;
        let mut authenticated = false;
        if let Some(secret) = &inner.signing_secret {
            if !intr.verify_signature(secret) {
                return Err(deny("Invalid interruption signature; refusing tampered approval."));
            }
            authenticated = true;
        }
        if let Some(store) = &inner.approval_store {
            if store.load_approval(&intr.interruption_id).await?.as_deref() != Some(payload.as_str()) {
                return Err(deny("Stored interruption differs or is missing; refusing resume."));
            }
            authenticated = true;
        }
        if !authenticated && intr.trusted_payload.0.as_deref() == Some(payload.as_str()) {
            authenticated = true;
        }

        // 5. tool scopes: this crate has no scoped tools, so a stored scope cannot be verified
        if let Some((id, _)) = intr.tool_scopes.iter().next() {
            let name = intr.pending.iter().find(|c| c.id == *id).map(|c| c.name.clone()).unwrap_or_default();
            return Err(deny(format!("Tool '{name}' target scope changed; a fresh approval/run is required.")));
        }

        let Resolved { approved, messages: edited, unknown } = resolve_decisions(&intr, &decisions, authenticated, &active)?;
        let mut messages = edited;

        let question_ids: BTreeSet<String> = intr.question_ids.iter().cloned().collect();

        // 11. durable runs re-attach their journal before the approval is spent: a spent or
        // already claimed approval is refused before anything is written
        let mut durable = DurableState::new(inner.checkpoint_store.clone());
        let mut stop = None;
        let mut definition_changed = None;
        let mut budget_warning = None;
        if let Some(store) = inner.checkpoint_store.clone().filter(|s| s.execution_store().is_some()) {
            let token = cfg.exec.cancel.child_token();
            if let Some(j) = AgentJournal::open(store, &intr.run_id, inner.lease_ttl, token.clone())? {
                let current = root.definition_digest()?;
                if let Some(snap) = j.peek().await? {
                    check_unclaimed(&snap.run.state, &snap.steps, snap.run.status, &intr)?;
                    // a run started under a budget scope continues only under a budget (nothing written yet)
                    budget_warning = super::budget::check_budget_scope(&inner, &intr.run_id, Some(&snap.run.state))?;
                }
                let scope = inner.run_budget.as_ref().map(|b| b.scope());
                if let Err(e) = j.begin_scoped(&new_lease_owner(), &current, &root.name(), Some(intr.turn), scope.as_ref()).await {
                    // a spent, claimed or finished approval is reported as such; otherwise the run is busy
                    if let Some(snap) = j.peek().await.ok().flatten() {
                        check_unclaimed(&snap.run.state, &snap.steps, snap.run.status, &intr)?;
                    }
                    return Err(e);
                }
                // checked again under the lease
                if let Err(e) = j.refuse_claimed(&intr).await {
                    j.close().await;
                    return Err(e);
                }
                if let Some(stored) = j.stored_digest().await.filter(|d| *d != current) {
                    definition_changed = Some((stored, current));
                }
                durable.journal = Some(j);
                durable.budget_warning = budget_warning;
                stop = Some(token);
            }
        }

        // 12. claim the decisions in the journal, then spend the approval (single use)
        if let Some(j) = durable.journal.clone() {
            let digests = intr.pending_digests()?;
            let actor = decisions.actor.clone().unwrap_or_else(|| "sdk:resume".into());
            let claim = build_claim(&intr, &digests, &approved, &decisions, &actor);
            let held = j.approval_claim().await;
            let was_paused = j.status().await == crate::durable::ExecutionStatus::Paused;
            if !unknown {
                // every call an approval pause asks about was gated (by its tool, a hook or a
                // re-approval): recorded with the claim, so a recovery without the hook still asks
                for waiting in &intr.pending {
                    if !question_ids.contains(&waiting.id) {
                        j.record_hook_gate(&crate::durable::call_step_key(intr.turn, &waiting.id, 1)).await;
                    }
                }
            }
            if let Err(e) = j.record_claim(claim).await {
                j.close().await;
                return Err(e);
            }
            if let Some(store) = &inner.approval_store {
                match store.consume_approval(&intr.interruption_id, &payload).await {
                    Ok(true) => {}
                    other => {
                        // not ours to use: the earlier claim stands, and a run that was waiting for a
                        // person waits again (one that was not paused keeps running and stays recoverable)
                        if was_paused {
                            j.state_set("approval_claim", held.unwrap_or(Value::Null)).await;
                            let mut keys = Vec::new();
                            if unknown {
                                for c in &intr.pending {
                                    keys.push(j.latest(intr.turn, &c.id).await.1);
                                }
                            }
                            let _ = j.pause(intr.pause_reason(), &keys).await;
                        } else {
                            let _ = j.restore_claim(held).await;
                        }
                        j.close().await;
                        return Err(match other {
                            Err(e) => e,
                            _ => deny("Interruption already consumed or expired; refusing replay."),
                        });
                    }
                }
            }
        } else if let Some(store) = &inner.approval_store {
            if !matches!(store.consume_approval(&intr.interruption_id, &payload).await, Ok(true)) {
                return Err(deny("Interruption already consumed or expired; refusing replay."));
            }
        }

        let remaining: Vec<ToolCall> = recover::unanswered(&messages).1;
        let engine_decisions = EngineDecisions {
            approved: approved.keys().cloned().collect(),
            rejected: decisions.reject.clone().into_iter().collect(),
            answers: decisions.answers.clone().into_iter().collect(),
            heal: HashMap::new(),
            approval_id: Some(intr.interruption_id.clone()),
        };

        // 13. rebuild the run state
        let msgs: Vec<Message> = std::mem::take(&mut messages);
        let journal = durable.journal.clone();
        let mut eng = Engine::rebuild(runner, root, active, &intr, msgs, &cfg, tx, durable, stop);
        eng.definition_changed = definition_changed;
        if let Some(j) = &journal {
            j.start_heartbeat().await;
        }
        let batch = ResumeBatch {
            calls: remaining,
            decisions: engine_decisions,
            outcomes: decisions.outcomes.clone().into_iter().collect(),
            actor: decisions.actor.clone().unwrap_or_else(|| "sdk:resume".into()),
            unknown,
        };
        Ok((eng, batch))
    }
}
