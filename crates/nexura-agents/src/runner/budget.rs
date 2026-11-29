//! Run-budget integration: attaching the budget to a run's `ExecutionContext`, the dispatch
//! frames that link reservations to steps, the scope check on resume / recover and the settlement
//! of open reservations on takeover and at the end of a run (see [`crate::run_budget`]).

use std::sync::Arc;

use nexura_core::{ExecutionContext, NexuraError, Result};
use serde_json::{json, Map, Value};

use super::engine::Engine;
use super::RunnerCfg;
use crate::durable::{is_any_lease_lost, DEFAULT_WORKSPACE};
use crate::events::{now_secs, RunEventType};
use crate::run_budget::{settle_run_reservations, BudgetScope, DispatchFrame, LinkedBudget, ReservationSettlement, SweepOptions};

/// Metadata key marking an `ExecutionContext` whose budget already goes through the run budget of
/// that scope (a nested run on the same runner must not admit twice).
const ATTACHED_KEY: &str = "nexura.run_budget";

/// Route the run's model and tool admissions through the runner's [`RunBudget`](crate::RunBudget)
/// (combined with a budget already in `exec`).
pub(super) fn attach_budget(cfg: &RunnerCfg, exec: &mut ExecutionContext) {
    let Some(run) = &cfg.run_budget else { return };
    let scope = run.scope().to_value();
    if exec.metadata.get(ATTACHED_KEY) == Some(&scope) {
        return;
    }
    let extra = exec.budget.take();
    exec.budget = Some(Arc::new(LinkedBudget { run: run.clone(), extra }));
    exec.metadata.insert(ATTACHED_KEY.into(), scope);
}

/// A run that started under a budget scope is continued only under a runner that has a run
/// budget (fail closed, before anything is written). A different scope is allowed and reported:
/// the returned value is the payload of a `budget_scope_changed` event.
pub(super) fn check_budget_scope(cfg: &RunnerCfg, run_id: &str, state: Option<&Map<String, Value>>) -> Result<Option<Value>> {
    let Some(recorded) = state.and_then(|s| s.get("budget_scope")).filter(|v| v.is_object()) else { return Ok(None) };
    let Some(budget) = &cfg.run_budget else {
        return Err(NexuraError::BudgetExceeded(format!(
            "Budget admission refused: run '{run_id}' was started under budget scope '{}' (workspace '{}'); continue it with RunnerBuilder::run_budget(..) for that scope.",
            recorded.get("run_id").and_then(Value::as_str).unwrap_or_default(),
            recorded.get("workspace_id").and_then(Value::as_str).unwrap_or_default()
        )));
    };
    let current = budget.scope();
    if BudgetScope::from_value(recorded).as_ref() == Some(&current) {
        return Ok(None);
    }
    Ok(Some(json!({
        "run_id": run_id,
        "recorded_scope": recorded,
        "current_scope": current.to_value(),
        "message": "the run continues under another budget scope, without the recorded scope's policy",
    })))
}

fn settled_value(done: &[ReservationSettlement]) -> Value {
    Value::Array(
        done.iter()
            .map(|d| {
                json!({
                    "reservation_id": d.reservation_id,
                    "action": match d.action {
                        crate::run_budget::ReservationAction::SettledUnknown => "settled_unknown",
                        crate::run_budget::ReservationAction::Released => "released",
                    },
                    "step_key": d.step_key,
                    "reason": d.reason,
                })
            })
            .collect(),
    )
}

impl Engine {
    /// The dispatch frame of one step of this run (the fencing token is the lease's now).
    pub(super) async fn budget_frame(&self, step_key: &str, tracked: bool) -> DispatchFrame {
        let (workspace, token) = match &self.durable.journal {
            Some(j) => (j.workspace_id().to_string(), j.fencing_token().await),
            None => (DEFAULT_WORKSPACE.to_string(), None),
        };
        DispatchFrame::new(workspace, self.run_id.clone(), step_key, tracked, token)
    }

    pub(super) fn emit_budget_scope_changed(&self) {
        if let Some(w) = &self.durable.budget_warning {
            self.emit(RunEventType::Custom, crate::data! {"name" => "budget_scope_changed", "data" => w.clone()});
        }
    }

    fn emit_settled(&self, context: &str, done: &[ReservationSettlement]) {
        if !done.is_empty() {
            self.emit(RunEventType::Custom, crate::data! {"name" => "budget_reservations_settled", "data" => json!({"context": context, "settlements": settled_value(done)})});
        }
    }

    /// Takeover (before any step runs): end the reservations the stopped owner left open. Errors
    /// propagate: nothing is dispatched while the ledger cannot be read.
    pub(super) async fn settle_takeover(&self, context: &str) -> Result<()> {
        let Some(budget) = self.runner.inner.run_budget.clone() else { return Ok(()) };
        let (workspace, steps) = match &self.durable.journal {
            Some(j) => (j.workspace_id().to_string(), Some(j.steps().await)),
            None => (DEFAULT_WORKSPACE.to_string(), None),
        };
        let own = budget.scope() == BudgetScope { workspace_id: workspace.clone(), run_id: self.run_id.clone() };
        let mut opts = SweepOptions::takeover(own);
        opts.context = context.to_string();
        let done = settle_run_reservations(&*budget, &workspace, &self.run_id, steps.as_ref(), &opts).await?;
        self.emit_settled(context, &done);
        Ok(())
    }

    /// The run ended: end its open reservations, fenced by the lease (renewed first, so a stale
    /// owner stops here) and only those made under a token no newer than ours. Never fails the
    /// run; what could not be settled is left for a takeover (`budget_settlement_*` events).
    pub(super) async fn settle_terminal(&mut self) {
        let Some(budget) = self.runner.inner.run_budget.clone() else { return };
        let (workspace, steps, mut opts) = match self.durable.journal.clone() {
            Some(j) => {
                if j.is_lost() || !j.held().await {
                    return;
                }
                let mut confirmed = false;
                for _ in 0..2 {
                    match j.renew().await {
                        Ok(()) => {
                            confirmed = true;
                            break;
                        }
                        Err(e) if is_any_lease_lost(&e) => return,
                        Err(_) => {} // a transient store error is retried once
                    }
                }
                if !confirmed {
                    self.emit(RunEventType::Custom, crate::data! {"name" => "budget_settlement_skipped", "data" => json!({"run_id": self.run_id, "reason": "the run lease could not be confirmed; its open reservations are left for recovery"})});
                    return;
                }
                let ws = j.workspace_id().to_string();
                let own = budget.scope() == BudgetScope { workspace_id: ws.clone(), run_id: self.run_id.clone() };
                (ws, Some(j.steps().await), SweepOptions::terminal(own, j.fencing_token().await, Some(now_secs())))
            }
            None => {
                let own = budget.scope() == BudgetScope { workspace_id: DEFAULT_WORKSPACE.into(), run_id: self.run_id.clone() };
                (DEFAULT_WORKSPACE.to_string(), None, SweepOptions::terminal(own, None, None))
            }
        };
        opts.context = "terminal".into();
        match settle_run_reservations(&*budget, &workspace, &self.run_id, steps.as_ref(), &opts).await {
            Ok(done) => self.emit_settled("terminal", &done),
            Err(e) => {
                let msg = super::engine::redact(&e.to_string());
                self.emit(RunEventType::Custom, crate::data! {"name" => "budget_settlement_failed", "data" => json!({"run_id": self.run_id, "error": msg})});
            }
        }
    }
}
