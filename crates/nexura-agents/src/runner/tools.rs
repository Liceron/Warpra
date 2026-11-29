//! Tool-call path: hidden-tool check, approval gate, batch execution, per-call pipeline.

use std::time::Duration;

use nexura_core::canonical::canonical_json;
use nexura_core::{NexuraError, ToolCall, ToolEffect};
use serde_json::{Map, Value};

use super::engine::{tripwire, Abort, BatchEntry, Engine, EngineDecisions, Step, FAILED_PREFIXES, R, UNKNOWN_RESULT};
use super::UnknownToolPolicy;
use crate::durable::{call_step_key, idempotency_key_for, StepIntent, DEFAULT_WORKSPACE};
use crate::events::RunEventType;
use crate::interruption::RunInterruption;
use crate::guardrails::GuardValue;
use crate::hooks::Hooks;
use crate::tool::{AgentTool, OnTimeout, ToolUseBehavior};

pub(super) struct Pending {
    pub call: ToolCall,
    pub tool: Option<AgentTool>,
}

pub(super) struct Outcome {
    pub text: String,
    pub reason: Option<&'static str>,
    pub is_error: bool,
}

impl Outcome {
    fn ok(text: String) -> Self {
        Self { text, reason: None, is_error: false }
    }
    fn fed_back(text: String, reason: &'static str) -> Self {
        Self { text, reason: Some(reason), is_error: true }
    }
}

pub(super) struct ToolRun {
    pub outcome: R<Outcome>,
    pub decisions: Vec<Map<String, Value>>,
}

fn fmt_g(f: f64) -> String {
    format!("{f}")
}

impl Engine {
    /// Whether a call waits for human approval: the tool's own flag or rule, a hook gate recorded
    /// for it (in this process or in the run's journal, so a recovery or resume without that hook
    /// still waits for a person), or else any hook's vote. Hooks add gates; they cannot remove the
    /// tool's own, and a gate a hook added is recorded before the call can be sent.
    pub(super) async fn needs_approval(&self, tool: &AgentTool, call: &ToolCall) -> bool {
        if tool.needs_approval(&self.ctx, &call.arguments) {
            return true;
        }
        let key = call_step_key(self.turn, &call.id, 1);
        let recorded = self.hook_gate_recorded(&key).await;
        if !recorded && tool.validate_arguments(&call.arguments).is_err() {
            // Never ask a human to approve a call that cannot run.
            return false;
        }
        if recorded {
            return true;
        }
        if self.hooks.tool_needs_approval(&self.ctx, &tool.info(), &call.arguments) != Some(true) {
            return false;
        }
        self.record_hook_gate(&key).await;
        true
    }

    async fn hook_gate_recorded(&self, key: &str) -> bool {
        if self.hook_gates.lock().contains(key) {
            return true;
        }
        match &self.durable.journal {
            Some(j) => j.hook_gates().await.iter().any(|g| g == key),
            None => false,
        }
    }

    pub(super) async fn record_hook_gate(&self, key: &str) {
        let prefix = format!("{}/", key.split('/').next().unwrap_or_default());
        {
            let mut g = self.hook_gates.lock();
            g.retain(|k| k.starts_with(&prefix));
            g.insert(key.to_string());
        }
        if let Some(j) = &self.durable.journal {
            j.record_hook_gate(key).await;
        }
    }

    pub(super) async fn tool_path(&mut self, calls: Vec<ToolCall>) -> R<Step> {
        // Hidden-tool check: the whole batch fails before anything runs or pauses.
        if self.runner.inner.unknown_tools == UnknownToolPolicy::Fail {
            for c in &calls {
                if self.callable_handoff(&c.name).is_none() && self.callable_tool(&c.name).is_none() {
                    return Err(NexuraError::UnknownTool { name: c.name.clone() }.into());
                }
            }
        }
        let mut pending: Vec<ToolCall> = Vec::new();
        for c in &calls {
            if let Some(t) = self.callable_tool(&c.name) {
                if self.needs_approval(&t, c).await {
                    pending.push(c.clone());
                }
            }
        }
        if !pending.is_empty() {
            return self.pause(pending).await;
        }
        self.run_batch_and_after(calls, None).await
    }

    pub(super) async fn run_batch_and_after(&mut self, calls: Vec<ToolCall>, decisions: Option<EngineDecisions>) -> R<Step> {
        self.run_tools(calls, decisions).await?;
        if self.apply_handoff().await? {
            return Ok(Step::Continue);
        }
        self.stop_at_tool().await
    }

    async fn run_tools(&mut self, calls: Vec<ToolCall>, decisions: Option<EngineDecisions>) -> R<()> {
        // calls of this batch that finished before a crash stay visible to `tool_use_behavior`
        self.batch = std::mem::take(&mut self.durable.recovered_batch);
        self.checkpoint("tools_pending").await?;
        let decisions = decisions.unwrap_or_default();
        let agent = self.agent.clone();
        let mut to_run: Vec<Pending> = Vec::new();
        for call in &calls {
            self.remaining()?;
            if let Some(h) = self.callable_handoff(&call.name) {
                self.finish_tools(std::mem::take(&mut to_run), &decisions).await?;
                self.dispatch_handoff(call, h).await?;
                continue;
            }
            let n = self.tool_calls_count as u64 + to_run.len() as u64 + 1;
            if n > self.root.cfg().max_tool_calls as u64 {
                return Err(NexuraError::MaxToolCallsExceeded(n as u32).into());
            }
            self.emit(
                RunEventType::ToolStarted,
                crate::data! {"tool_call_id" => call.id.clone(), "tool_name" => call.name.clone(), "arguments" => call.arguments.clone()},
            );
            let tool = self.callable_tool(&call.name);
            if tool.is_none() && self.runner.inner.unknown_tools == UnknownToolPolicy::Fail {
                return Err(NexuraError::UnknownTool { name: call.name.clone() }.into());
            }
            to_run.push(Pending { call: call.clone(), tool });
            if !agent.cfg().parallel_tool_calls {
                self.finish_tools(std::mem::take(&mut to_run), &decisions).await?;
            }
        }
        self.finish_tools(to_run, &decisions).await?;
        self.drain_nested();
        Ok(())
    }

    fn may_end_run(&self, name: &str) -> bool {
        match &self.agent.cfg().tool_use_behavior {
            ToolUseBehavior::RunLlmAgain => false,
            ToolUseBehavior::StopOnFirstTool => true,
            ToolUseBehavior::StopAtTools(n) => n.iter().any(|x| x == name),
        }
    }

    async fn finish_tools(&mut self, batch: Vec<Pending>, decisions: &EngineDecisions) -> R<()> {
        if batch.is_empty() {
            return Ok(());
        }
        self.sync_ctx();
        let mut rx = self.cust_rx.take().expect("custom event channel");
        let results: Vec<ToolRun> = {
            let this = &*self;
            let joined = futures::future::join_all(batch.iter().map(|p| this.invoke_tool(p, decisions)));
            tokio::pin!(joined);
            loop {
                tokio::select! {
                    biased;
                    Some(ev) = rx.recv() => this.emit_custom(ev),
                    res = &mut joined => break res,
                }
            }
        };
        while let Ok(ev) = rx.try_recv() {
            self.emit_custom(ev);
        }
        self.cust_rx = Some(rx);
        if results.iter().any(|r| matches!(r.outcome, Err(Abort::Cancelled))) {
            return Err(Abort::Cancelled);
        }
        let has_checks = !self.agent.cfg().output_guardrails.is_empty() || !self.hooks.output_guardrails(&self.ctx, &self.agent).is_empty();
        let mut first_err: Option<Abort> = None;
        for (p, run) in batch.iter().zip(results) {
            self.flush_decisions(run.decisions);
            match run.outcome {
                Ok(o) => {
                    self.tool_calls_count += 1;
                    if let Some(reason) = o.reason {
                        self.emit(
                            RunEventType::Retry,
                            crate::data! {"reason" => reason, "tool_call_id" => p.call.id.clone(), "tool_name" => p.call.name.clone()},
                        );
                    }
                    let mut data = crate::data! {"tool_call_id" => p.call.id.clone(), "tool_name" => p.call.name.clone()};
                    if self.may_end_run(&p.call.name) && has_checks {
                        data.insert("result_withheld".into(), true.into());
                    } else {
                        data.insert("result".into(), o.text.clone().into());
                    }
                    self.emit(RunEventType::ToolCompleted, data);
                    self.push_tool_message(&p.call, o.text.clone(), o.is_error || o.reason.is_some());
                    let ok = o.reason.is_none() && !o.is_error && o.text != UNKNOWN_RESULT && !FAILED_PREFIXES.iter().any(|f| o.text.starts_with(f));
                    let uncertain = o.reason == Some("tool_timeout");
                    let text = o.text.clone();
                    self.batch.push(BatchEntry { name: p.call.name.clone(), text: o.text, ok });
                    self.checkpoint("tools_pending").await?;
                    // the outcome is journaled only after the result is in the checkpoint
                    let step_key = self.durable.dispatched.lock().remove(&p.call.id);
                    if let (Some(j), Some(k)) = (&self.durable.journal, step_key) {
                        j.record_outcome(&k, &text, uncertain).await?;
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        self.drain_nested();
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub(super) async fn invoke_tool(&self, p: &Pending, dec: &EngineDecisions) -> ToolRun {
        let mut sink = Vec::new();
        let outcome = self.invoke_inner(p, dec, &mut sink).await;
        ToolRun { outcome, decisions: sink }
    }

    fn retries_of(&self, name: &str) -> u32 {
        self.tool_retries.lock().get(name).copied().unwrap_or(0)
    }

    fn bump_retries(&self, name: &str) {
        *self.tool_retries.lock().entry(name.to_string()).or_insert(0) += 1;
    }

    fn invalid_arguments(&self, tool: &AgentTool, name: &str, message: String) -> R<Outcome> {
        let retries = self.retries_of(name);
        match tool.opts.max_retries {
            Some(max) if retries < max => {
                self.bump_retries(name);
                Ok(Outcome::fed_back(format!("Invalid arguments for '{name}': {message}"), "invalid_arguments"))
            }
            _ => Err(NexuraError::ToolValidation { tool: name.to_string(), message }.into()),
        }
    }

    fn model_retry(&self, tool: &AgentTool, name: &str, message: String) -> R<Outcome> {
        let retries = self.retries_of(name);
        if retries >= tool.opts.max_retries.unwrap_or(1) {
            return Err(NexuraError::ToolExecution { tool: name.to_string(), message: format!("model retry limit reached: {message}") }.into());
        }
        self.bump_retries(name);
        Ok(Outcome::fed_back(format!("Retry requested by tool '{name}': {message}"), "model_retry"))
    }

    async fn sleep_cancellable(&self, d: Duration) -> R<()> {
        let cancel = self.ctx.exec.cancel.clone();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(Abort::Cancelled),
            _ = tokio::time::sleep(d) => Ok(()),
        }
    }

    async fn invoke_inner(&self, p: &Pending, dec: &EngineDecisions, sink: &mut Vec<Map<String, Value>>) -> R<Outcome> {
        let call = &p.call;
        let name = call.name.as_str();
        // 1. human decisions (resume)
        if let Some(reason) = dec.rejected.get(&call.id) {
            let r = if reason.is_empty() { "no reason given" } else { reason.as_str() };
            return Ok(Outcome::fed_back(format!("Tool call rejected by a human reviewer: {r}"), "rejected"));
        }
        if let Some(answer) = dec.answers.get(&call.id) {
            if let Some(k) = dec.heal.get(&call.id) {
                self.durable.dispatched.lock().insert(call.id.clone(), k.clone());
            }
            return Ok(Outcome::ok(answer.clone()));
        }
        let Some(tool) = &p.tool else {
            let mut names: Vec<String> = self.offered_tools.keys().cloned().chain(self.offered_handoffs.keys().cloned()).collect();
            names.sort();
            return Ok(Outcome::fed_back(format!("Unknown tool '{name}'. Available tools: {}.", names.join(", ")), "unknown_tool"));
        };
        // 2. per-call context
        let step_key = match &self.durable.journal {
            Some(j) => j.dispatch_key(self.turn, &call.id).await,
            None => call_step_key(self.turn, &call.id, 1),
        };
        let workspace = match &self.durable.journal {
            Some(j) => j.workspace_id().to_string(),
            None => DEFAULT_WORKSPACE.to_string(),
        };
        let key = idempotency_key_for(&workspace, &self.run_id, &step_key);
        let mut ctx = self.ctx.for_tool(&call.id, name, self.retries_of(name), key.clone(), self.ctx.messages.clone(), Some(tool.info()));
        ctx.approval_granted = dec.approved.contains(&call.id);
        // 3. tool input guardrails (they see a copy of the arguments)
        for g in &tool.opts.input_guardrails {
            let v = GuardValue::Json(call.arguments.clone());
            let res = self.check_guardrail(g, &ctx, "tool_input", &v, Some((name, call.id.as_str())), sink).await?;
            if res.tripwire {
                return Err(tripwire(&g.name(), "tool input", Some(name)).into());
            }
            if let Some(rej) = res.rejection {
                return Ok(Outcome::fed_back(format!("Tool call blocked by guardrail '{}': {rej}", g.name()), "guardrail_rejected"));
            }
        }
        // 4. validation
        if let Err(msg) = tool.validate_arguments(&call.arguments) {
            return self.invalid_arguments(tool, name, msg);
        }
        // 5. cache
        let cache_key = if tool.opts.cache { Some(format!("{name}\u{0}{}", canonical_json(&call.arguments)?)) } else { None };
        if let Some(k) = &cache_key {
            if let Some(hit) = self.tool_cache.lock().get(k) {
                return Ok(Outcome::ok(hit.clone()));
            }
        }
        // 6. before_tool hook, else execute
        let hooks = self.hooks.clone();
        let mut answered = false;
        let mut outcome = match self.bounded(hooks.before_tool(&ctx, call)).await {
            Ok(Some(text)) => {
                answered = true;
                Outcome::ok(text)
            }
            Ok(None) => {
                let approval = if dec.approved.contains(&call.id) { dec.approval_id.as_deref() } else { None };
                self.record_intent(tool, call, &step_key, &key, approval).await?;
                // reservations made by the tool (sub-agents) are linked to this call's step; an
                // intent is committed before a non-pure call on a journaled run, so only those are "tracked"
                let frame = self.budget_frame(&step_key, self.durable.journal.is_some() && tool.effect() != ToolEffect::Pure).await;
                crate::run_budget::dispatch_scope(frame, self.execute_with_retry(tool, call, &ctx)).await?
            }
            Err(Abort::Error(NexuraError::ModelRetry(m))) => return self.model_retry(tool, name, m),
            Err(e) => return Err(e),
        };
        if outcome.reason.is_some() {
            return Ok(outcome);
        }
        // 7. after_tool may rewrite the result
        if let Some(new) = self.bounded(hooks.after_tool(&ctx, call, &outcome.text)).await? {
            outcome.text = new;
        }
        if !answered {
            if let Some(k) = &cache_key {
                if !outcome.is_error {
                    self.tool_cache.lock().insert(k.clone(), outcome.text.clone());
                }
            }
        }
        // 8. tool output guardrails
        for g in &tool.opts.output_guardrails {
            let v = GuardValue::Text(outcome.text.clone());
            let res = self.check_guardrail(g, &ctx, "tool_output", &v, Some((name, call.id.as_str())), sink).await?;
            if res.tripwire {
                return Err(tripwire(&g.name(), "tool output", Some(name)).into());
            }
            if let Some(rej) = res.rejection {
                return Ok(Outcome::fed_back(format!("Tool result blocked by guardrail '{}': {rej}", g.name()), "guardrail_rejected"));
            }
            if let Some(new) = res.replacement {
                outcome.text = new;
            }
        }
        Ok(outcome)
    }

    /// Commit the step intent (and a pending effect) just before a non-pure tool starts. A re-run
    /// of the same attempt after a crash keeps its intent and idempotency key.
    async fn record_intent(&self, tool: &AgentTool, call: &ToolCall, step_key: &str, key: &str, approval_id: Option<&str>) -> R<()> {
        let Some(j) = &self.durable.journal else { return Ok(()) };
        if tool.effect() == ToolEffect::Pure {
            return Ok(()); // pure calls are not journaled
        }
        let mut intent = StepIntent::new(step_key, RunInterruption::action_digest(call, None)?, key, tool.effect());
        // an approved call is dispatched under the approval that allowed it (claimed, never reused)
        intent.approval_id = approval_id.map(str::to_string);
        j.record_intent(intent, &call.name).await?;
        self.durable.dispatched.lock().insert(call.id.clone(), step_key.to_string());
        Ok(())
    }

    async fn execute_with_retry(&self, tool: &AgentTool, call: &ToolCall, ctx: &crate::context::RunContext) -> R<Outcome> {
        let name = call.name.as_str();
        let mut attempt: u32 = 1;
        loop {
            let remaining = self.remaining()?;
            let own = tool.opts.timeout;
            let effective = match (own, remaining) {
                (Some(o), Some(r)) => Some(o.min(r)),
                (Some(o), None) => Some(o),
                (None, r) => r,
            };
            let cancel = self.ctx.exec.cancel.clone();
            let fut = tool.inner.call(call.arguments.clone(), ctx);
            let timed = async {
                match effective {
                    Some(d) => tokio::time::timeout(d, fut).await.map_err(|_| ()),
                    None => Ok(fut.await),
                }
            };
            let result = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(Abort::Cancelled),
                r = timed => r,
            };
            let may_retry = |e: Option<&NexuraError>, attempt: u32| -> Option<Duration> {
                let retry = tool.opts.retry.as_ref()?;
                if tool.side_effecting() || attempt >= retry.max_attempts {
                    return None;
                }
                if let Some(e) = e {
                    if !(retry.retry_on)(e) {
                        return None;
                    }
                }
                let d = retry.delay(attempt);
                match remaining {
                    Some(r) if d >= r => None,
                    _ => Some(d),
                }
            };
            match result {
                Err(()) => {
                    let own_hit = own.is_some_and(|o| remaining.is_none_or(|r| o < r));
                    if !own_hit {
                        return Err(NexuraError::ModelTimeout.into());
                    }
                    if let Some(d) = may_retry(None, attempt) {
                        self.sleep_cancellable(d).await?;
                        attempt += 1;
                        continue;
                    }
                    let secs = own.map(|o| o.as_secs_f64()).unwrap_or_default();
                    return match tool.opts.on_timeout {
                        OnTimeout::TellModel => Ok(Outcome::fed_back(
                            format!("Tool call timed out: '{name}' did not finish within {}s.", fmt_g(secs)),
                            "tool_timeout",
                        )),
                        OnTimeout::Fail => Err(NexuraError::ToolExecution { tool: name.to_string(), message: format!("timed out after {}s", fmt_g(secs)) }.into()),
                    };
                }
                Ok(Ok(out)) => {
                    return Ok(Outcome { text: out.content, reason: None, is_error: out.is_error });
                }
                Ok(Err(NexuraError::ModelRetry(m))) => return self.model_retry(tool, name, m),
                Ok(Err(NexuraError::ToolValidation { message, .. })) => return self.invalid_arguments(tool, name, message),
                Ok(Err(NexuraError::Cancelled)) => return Err(Abort::Cancelled),
                Ok(Err(e)) => {
                    if let Some(d) = may_retry(Some(&e), attempt) {
                        self.sleep_cancellable(d).await?;
                        attempt += 1;
                        continue;
                    }
                    return Err(match e {
                        NexuraError::ToolExecution { .. } => e.into(),
                        other => NexuraError::ToolExecution { tool: name.to_string(), message: other.to_string() }.into(),
                    });
                }
            }
        }
    }
}
