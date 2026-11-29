//! Lifecycle hooks with default no-op methods, and `ComposedHooks`.

use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Message, ModelResponse, Result, ToolCall, ToolEffect};
use serde_json::Value;

use crate::agent::Agent;
use crate::context::RunContext;
use crate::guardrails::DynGuardrail;

/// Frozen metadata about a tool, given to hooks and policy.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolInfo {
    /// Tool name.
    pub name: String,
    /// Where the tool came from (`builtin:ask_user`, `agent:<name>`, `handoff`, `rust:<name>`...).
    pub origin: String,
    /// Recovery class.
    pub effect: ToolEffect,
    /// Static approval flag (rule closures are evaluated by the runner).
    pub requires_approval: bool,
    /// Tags (`handoff:<target>`, `toolset:<name>`, ...).
    pub tags: Vec<String>,
}

/// Hooks around a run. Every method defaults to a no-op.
#[async_trait]
#[allow(unused_variables)]
pub trait Hooks: Send + Sync {
    /// Once at the start of a run (and not on resume).
    async fn on_run_start(&self, ctx: &RunContext) -> Result<()> {
        Ok(())
    }
    /// Before each model call; `Some(response)` answers without calling (or billing) the model.
    async fn before_model(&self, ctx: &RunContext, messages: &[Message]) -> Result<Option<ModelResponse>> {
        Ok(None)
    }
    /// After each model call; `Some(response)` replaces the reply (billing is unchanged).
    async fn after_model(&self, ctx: &RunContext, response: &ModelResponse) -> Result<Option<ModelResponse>> {
        Ok(None)
    }
    /// Before a tool runs. `Some(text)` answers instead of running; `Err(ModelRetry)` refuses.
    async fn before_tool(&self, ctx: &RunContext, call: &ToolCall) -> Result<Option<String>> {
        Ok(None)
    }
    /// After a tool ran; `Some(text)` rewrites the result.
    async fn after_tool(&self, ctx: &RunContext, call: &ToolCall, result: &str) -> Result<Option<String>> {
        Ok(None)
    }
    /// Vote on whether a call needs approval (`Some(true)` adds a gate; hooks cannot remove one).
    fn tool_needs_approval(&self, ctx: &RunContext, tool: &ToolInfo, arguments: &Value) -> Option<bool> {
        None
    }
    /// Extra input guardrails (run only for the starting agent).
    fn input_guardrails(&self, ctx: &RunContext, agent: &Agent) -> Vec<DynGuardrail> {
        Vec::new()
    }
    /// Extra output guardrails.
    fn output_guardrails(&self, ctx: &RunContext, agent: &Agent) -> Vec<DynGuardrail> {
        Vec::new()
    }
    /// Once when the run completes.
    async fn on_run_end(&self, ctx: &RunContext, output: &Value) -> Result<()> {
        Ok(())
    }
    /// When an agent takes over (start and after handoff).
    async fn on_agent_start(&self, ctx: &RunContext, agent: &Agent) -> Result<()> {
        Ok(())
    }
    /// When an agent finishes or hands off (`output` is `None` on handoff).
    async fn on_agent_end(&self, ctx: &RunContext, agent: &Agent, output: Option<&Value>) -> Result<()> {
        Ok(())
    }
    /// On a handoff, after the transcript was switched.
    async fn on_handoff(&self, ctx: &RunContext, source: &Agent, target: &Agent) -> Result<()> {
        Ok(())
    }
    /// `Some` when this object is a [`ComposedHooks`]; used to flatten compositions so a hooks
    /// object met twice (inherited, process default, runner) runs once. Do not override.
    fn as_composed(&self) -> Option<&ComposedHooks> {
        None
    }
}

/// Shared hooks handle.
pub type DynHooks = Arc<dyn Hooks>;

/// Several hooks as one: start/handoff hooks in list order, end hooks in reverse order,
/// `before_*` first non-`None` wins, `after_*` in reverse order each seeing the current value,
/// approval votes OR-ed, guardrails concatenated.
#[derive(Clone, Default)]
pub struct ComposedHooks {
    hooks: Vec<DynHooks>,
}

impl ComposedHooks {
    /// Compose `hooks`: nested compositions are flattened and the same object twice is used once.
    pub fn new(hooks: Vec<DynHooks>) -> Self {
        Self { hooks: flatten_unique(hooks) }
    }

    /// The members in composition order.
    pub fn members(&self) -> &[DynHooks] {
        &self.hooks
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }
}

#[async_trait]
impl Hooks for ComposedHooks {
    fn as_composed(&self) -> Option<&ComposedHooks> {
        Some(self)
    }
    async fn on_run_start(&self, ctx: &RunContext) -> Result<()> {
        for h in &self.hooks {
            h.on_run_start(ctx).await?;
        }
        Ok(())
    }
    async fn before_model(&self, ctx: &RunContext, messages: &[Message]) -> Result<Option<ModelResponse>> {
        for h in &self.hooks {
            if let Some(r) = h.before_model(ctx, messages).await? {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }
    async fn after_model(&self, ctx: &RunContext, response: &ModelResponse) -> Result<Option<ModelResponse>> {
        let mut current: Option<ModelResponse> = None;
        for h in self.hooks.iter().rev() {
            let seen = current.as_ref().unwrap_or(response);
            if let Some(r) = h.after_model(ctx, seen).await? {
                current = Some(r);
            }
        }
        Ok(current)
    }
    async fn before_tool(&self, ctx: &RunContext, call: &ToolCall) -> Result<Option<String>> {
        for h in &self.hooks {
            if let Some(r) = h.before_tool(ctx, call).await? {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }
    async fn after_tool(&self, ctx: &RunContext, call: &ToolCall, result: &str) -> Result<Option<String>> {
        let mut current: Option<String> = None;
        for h in self.hooks.iter().rev() {
            let seen = current.as_deref().unwrap_or(result);
            if let Some(r) = h.after_tool(ctx, call, seen).await? {
                current = Some(r);
            }
        }
        Ok(current)
    }
    fn tool_needs_approval(&self, ctx: &RunContext, tool: &ToolInfo, arguments: &Value) -> Option<bool> {
        for h in &self.hooks {
            if h.tool_needs_approval(ctx, tool, arguments) == Some(true) {
                return Some(true);
            }
        }
        None
    }
    fn input_guardrails(&self, ctx: &RunContext, agent: &Agent) -> Vec<DynGuardrail> {
        self.hooks.iter().flat_map(|h| h.input_guardrails(ctx, agent)).collect()
    }
    fn output_guardrails(&self, ctx: &RunContext, agent: &Agent) -> Vec<DynGuardrail> {
        self.hooks.iter().flat_map(|h| h.output_guardrails(ctx, agent)).collect()
    }
    async fn on_run_end(&self, ctx: &RunContext, output: &Value) -> Result<()> {
        for h in self.hooks.iter().rev() {
            h.on_run_end(ctx, output).await?;
        }
        Ok(())
    }
    async fn on_agent_start(&self, ctx: &RunContext, agent: &Agent) -> Result<()> {
        for h in &self.hooks {
            h.on_agent_start(ctx, agent).await?;
        }
        Ok(())
    }
    async fn on_agent_end(&self, ctx: &RunContext, agent: &Agent, output: Option<&Value>) -> Result<()> {
        for h in self.hooks.iter().rev() {
            h.on_agent_end(ctx, agent, output).await?;
        }
        Ok(())
    }
    async fn on_handoff(&self, ctx: &RunContext, source: &Agent, target: &Agent) -> Result<()> {
        for h in &self.hooks {
            h.on_handoff(ctx, source, target).await?;
        }
        Ok(())
    }
}

fn same_hooks(a: &DynHooks, b: &DynHooks) -> bool {
    // compare the data pointers only: the vtable part of a `dyn` pointer is not a stable identity
    std::ptr::eq(Arc::as_ptr(a) as *const (), Arc::as_ptr(b) as *const ())
}

/// Flatten nested [`ComposedHooks`] and drop repeated objects (first position wins).
fn flatten_unique(hooks: impl IntoIterator<Item = DynHooks>) -> Vec<DynHooks> {
    let mut out: Vec<DynHooks> = Vec::new();
    for h in hooks {
        let members: Vec<DynHooks> = match h.as_composed() {
            Some(c) => c.hooks.clone(),
            None => vec![h],
        };
        for m in members {
            if !out.iter().any(|o| same_hooks(o, &m)) {
                out.push(m);
            }
        }
    }
    out
}

// ------------------------------------------------------------------ inheritance and defaults

tokio::task_local! {
    /// The hooks of the run in progress on this task (nested runs started inside inherit them).
    static ACTIVE_HOOKS: Vec<DynHooks>;
}

#[derive(Default)]
struct DefaultSlot {
    hooks: Option<DynHooks>,
    locked: bool,
}

fn default_slot() -> &'static parking_lot::RwLock<DefaultSlot> {
    static SLOT: std::sync::OnceLock<parking_lot::RwLock<DefaultSlot>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| parking_lot::RwLock::new(DefaultSlot::default()))
}

/// Install hooks (a policy) that every [`Runner`](crate::Runner) in this process uses, before its
/// own hooks (which cannot remove them). `None` removes the default. Runs already in progress
/// keep the hooks they started with.
///
/// `locked = true` makes the default binding for the rest of the process: later calls that
/// remove or replace it, and `RunnerBuilder::default_hooks(false)`, fail with a validation error.
/// Installing the same object again is allowed.
pub fn set_default_hooks(hooks: Option<DynHooks>, locked: bool) -> Result<()> {
    let mut slot = default_slot().write();
    let same = match (&slot.hooks, &hooks) {
        (Some(a), Some(b)) => same_hooks(a, b),
        (None, None) => true,
        _ => false,
    };
    if slot.locked && !same {
        return Err(nexura_core::NexuraError::Validation(
            "The default hooks are locked by the operator (set_default_hooks(.., locked = true)); they cannot be replaced or removed in this process.".into(),
        ));
    }
    let installed = hooks.is_some();
    slot.hooks = hooks;
    slot.locked = slot.locked || (locked && installed);
    Ok(())
}

/// The process default hooks (`None` when unset).
pub fn default_hooks() -> Option<DynHooks> {
    default_slot().read().hooks.clone()
}

/// True when the process default was installed with `locked = true`.
pub fn default_hooks_locked() -> bool {
    default_slot().read().locked
}

/// Remove a locked default. For test fixtures only; never call it in application code.
#[doc(hidden)]
pub fn unlock_default_hooks_for_tests() {
    *default_slot().write() = DefaultSlot::default();
}

/// The hooks of the run in progress on the current task (empty outside a run): what a run
/// started now inherits.
pub fn active_hooks() -> Vec<DynHooks> {
    ACTIVE_HOOKS.try_with(Clone::clone).unwrap_or_default()
}

/// The hooks a run started now uses, before the agent's own: the inherited active hooks, the
/// process default (left out when `use_default` is false and the default is not locked), then
/// `own`; each object once.
pub fn effective_hooks(own: &[DynHooks], use_default: bool) -> ComposedHooks {
    let default = {
        let slot = default_slot().read();
        if use_default || slot.locked {
            slot.hooks.clone()
        } else {
            None
        }
    };
    let mut all = active_hooks();
    all.extend(default);
    all.extend(own.iter().cloned());
    ComposedHooks::new(all)
}

/// Run `fut` with `hooks` as the active hooks: runs started inside inherit them. Not leaked to
/// the caller.
pub async fn scoped<F: std::future::Future>(hooks: Vec<DynHooks>, fut: F) -> F::Output {
    ACTIVE_HOOKS.scope(hooks, fut).await
}

pub(crate) fn scope_future<F: std::future::Future>(hooks: Vec<DynHooks>, fut: F) -> impl std::future::Future<Output = F::Output> {
    ACTIVE_HOOKS.scope(hooks, fut)
}
