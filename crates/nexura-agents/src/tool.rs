//! Agent-side tool wrapper: [`RunTool`] (context-aware tools), [`AgentTool`] (a tool plus its
//! runner options: approval rule, timeout, retry, guardrails ...) and `tool_use_behavior`.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result, Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use serde_json::{json, Value};

use crate::context::RunContext;
use crate::durable::{ReconcileResult, StepIntent};
use crate::guardrails::DynGuardrail;
use crate::hooks::ToolInfo;
use crate::json_schema::validate_instance;

/// A tool that receives the full [`RunContext`] (shared state, deps, events, usage).
///
/// Plain `nexura_core::Tool`s only see a *snapshot* of the state; implement `RunTool` when
/// the tool must write `RunContext.state` or call `ctx.emit`.
#[async_trait]
pub trait RunTool: Send + Sync {
    /// JSON-schema spec offered to the model.
    fn spec(&self) -> ToolSpec;
    /// Recovery class (default non-idempotent, i.e. side-effecting).
    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }
    /// Static approval requirement.
    fn requires_approval(&self) -> bool {
        false
    }
    /// Free-form tags.
    fn tags(&self) -> Vec<String> {
        Vec::new()
    }
    /// Origin label.
    fn origin(&self) -> String {
        format!("rust:{}", self.spec().name)
    }
    /// Execute with validated arguments.
    async fn call(&self, arguments: Value, ctx: &RunContext) -> Result<ToolOutput>;
    /// Recovery hook of [`ToolEffect::Reconcilable`] tools: after a crash, decide whether the
    /// call recorded in `intent` was applied. `ctx.idempotency_key` is the key it was sent
    /// with. The default (and any `Err`) answers `Unknown`, which pauses the run.
    async fn reconcile(&self, ctx: &RunContext, intent: &StepIntent) -> Result<ReconcileResult> {
        let _ = (ctx, intent);
        Ok(ReconcileResult::Unknown)
    }
}

struct CoreTool(Arc<dyn Tool>);

#[async_trait]
impl RunTool for CoreTool {
    fn spec(&self) -> ToolSpec {
        self.0.spec()
    }
    fn effect(&self) -> ToolEffect {
        self.0.effect()
    }
    fn requires_approval(&self) -> bool {
        self.0.requires_approval()
    }
    fn tags(&self) -> Vec<String> {
        self.0.tags()
    }
    fn origin(&self) -> String {
        format!("rust:{}", self.0.name())
    }
    async fn call(&self, arguments: Value, ctx: &RunContext) -> Result<ToolOutput> {
        let mut exec = ctx.exec.clone();
        exec.run_id = Some(ctx.run_id.clone());
        exec.agent_name = Some(ctx.agent_name.clone());
        exec.node_id = Some(format!("{}:tool:{}", ctx.agent_name, ctx.tool_name.clone().unwrap_or_default()));
        if let Some(k) = &ctx.idempotency_key {
            // core tools have no key field: it travels in the execution metadata
            exec.metadata.insert("idempotency_key".into(), Value::String(k.clone()));
        }
        let tc = ToolContext {
            exec,
            tool_call_id: ctx.tool_call_id.clone(),
            state: Some(Value::Object(ctx.state_snapshot())),
            approval_granted: ctx.approval_granted,
        };
        self.0.call(arguments, &tc).await
    }
}

/// What happens when a tool's own timeout elapses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnTimeout {
    /// Feed "Tool call timed out ..." back to the model and continue (default).
    #[default]
    TellModel,
    /// Fail the run.
    Fail,
}

/// Automatic retry of transient tool failures (pure/idempotent tools only).
#[derive(Clone)]
pub struct ToolRetry {
    /// Total attempts (>= 1).
    pub max_attempts: u32,
    /// Delay before the second attempt.
    pub initial_delay: Duration,
    /// Multiplier per attempt (>= 1).
    pub backoff: f64,
    /// Delay cap.
    pub max_delay: Duration,
    /// Which errors are transient (default: retryable provider/transport errors and timeouts).
    pub retry_on: Arc<dyn Fn(&NexuraError) -> bool + Send + Sync>,
}

impl Default for ToolRetry {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            initial_delay: Duration::from_millis(500),
            backoff: 2.0,
            max_delay: Duration::from_secs(8),
            retry_on: Arc::new(|e| e.is_retryable() || matches!(e, NexuraError::Http(_) | NexuraError::ModelTimeout)),
        }
    }
}

impl ToolRetry {
    /// `min(max_delay, initial_delay * backoff^(attempt-1))`.
    pub fn delay(&self, attempt: u32) -> Duration {
        let secs = self.initial_delay.as_secs_f64() * self.backoff.powi(attempt.saturating_sub(1) as i32);
        Duration::from_secs_f64(secs.min(self.max_delay.as_secs_f64()))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_attempts < 1 || self.backoff < 1.0 || !self.backoff.is_finite() {
            return Err(NexuraError::Validation("ToolRetry needs max_attempts >= 1 and backoff >= 1".into()));
        }
        Ok(())
    }
}

/// Rule deciding per call whether approval is required.
pub type ApprovalRule = Arc<dyn Fn(&RunContext, &Value) -> bool + Send + Sync>;
/// Reconcile hook override: `(ctx with the original idempotency key, intent) -> verdict`.
pub type ReconcileFn = Arc<dyn Fn(RunContext, StepIntent) -> futures::future::BoxFuture<'static, Result<ReconcileResult>> + Send + Sync>;
/// Rule deciding whether a tool is offered on this call.
pub type EnabledRule = Arc<dyn Fn(&RunContext) -> bool + Send + Sync>;

#[derive(Clone)]
pub(crate) struct ToolOptions {
    pub approval: Option<ApprovalRule>,
    pub always_approval: bool,
    pub timeout: Option<Duration>,
    pub on_timeout: OnTimeout,
    pub retry: Option<ToolRetry>,
    pub max_retries: Option<u32>,
    pub enabled: Option<EnabledRule>,
    pub cache: bool,
    pub asks_user: bool,
    pub tags: Vec<String>,
    pub origin: Option<String>,
    pub input_guardrails: Vec<DynGuardrail>,
    pub output_guardrails: Vec<DynGuardrail>,
    pub reconcile: Option<ReconcileFn>,
}

impl Default for ToolOptions {
    fn default() -> Self {
        Self {
            approval: None,
            always_approval: false,
            timeout: None,
            on_timeout: OnTimeout::TellModel,
            retry: None,
            max_retries: Some(1),
            enabled: None,
            cache: false,
            asks_user: false,
            tags: Vec::new(),
            origin: None,
            input_guardrails: Vec::new(),
            output_guardrails: Vec::new(),
            reconcile: None,
        }
    }
}

/// A tool as registered on an [`Agent`](crate::Agent): the executable plus runner options.
#[derive(Clone)]
pub struct AgentTool {
    pub(crate) inner: Arc<dyn RunTool>,
    pub(crate) opts: Arc<ToolOptions>,
}

impl std::fmt::Debug for AgentTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentTool").field("name", &self.name()).finish()
    }
}

impl From<Arc<dyn Tool>> for AgentTool {
    fn from(t: Arc<dyn Tool>) -> Self {
        AgentTool::from_core(t)
    }
}

impl AgentTool {
    /// Wrap a `nexura_core::Tool`.
    pub fn from_core(tool: Arc<dyn Tool>) -> Self {
        Self { inner: Arc::new(CoreTool(tool)), opts: Arc::default() }
    }

    /// Wrap a context-aware tool.
    pub fn from_run_tool(tool: Arc<dyn RunTool>) -> Self {
        Self { inner: tool, opts: Arc::default() }
    }

    fn with(mut self, f: impl FnOnce(&mut ToolOptions)) -> Self {
        f(Arc::make_mut(&mut self.opts));
        self
    }

    /// Always require a human approval.
    pub fn requires_approval(self) -> Self {
        self.with(|o| o.always_approval = true)
    }
    /// Require approval when `rule(ctx, arguments)` is true.
    pub fn requires_approval_if(self, rule: impl Fn(&RunContext, &Value) -> bool + Send + Sync + 'static) -> Self {
        self.with(|o| o.approval = Some(Arc::new(rule)))
    }
    /// Tool-own timeout.
    pub fn timeout(self, d: Duration) -> Self {
        self.with(|o| o.timeout = Some(d))
    }
    /// Timeout behaviour.
    pub fn on_timeout(self, b: OnTimeout) -> Self {
        self.with(|o| o.on_timeout = b)
    }
    /// Retry policy (pure/idempotent tools only; checked when the agent is built).
    pub fn retry(self, r: ToolRetry) -> Self {
        self.with(|o| o.retry = Some(r))
    }
    /// How often invalid arguments / `ModelRetry` are fed back before failing; `None` = fatal.
    pub fn max_retries(self, n: Option<u32>) -> Self {
        self.with(|o| o.max_retries = n)
    }
    /// Offer the tool only when the rule is true.
    pub fn enabled_if(self, rule: impl Fn(&RunContext) -> bool + Send + Sync + 'static) -> Self {
        self.with(|o| o.enabled = Some(Arc::new(rule)))
    }
    /// Cache results per run for identical arguments (pure/idempotent tools only).
    pub fn cache(self) -> Self {
        self.with(|o| o.cache = true)
    }
    /// Extra tags.
    pub fn tag(self, t: impl Into<String>) -> Self {
        let t = t.into();
        self.with(|o| o.tags.push(t))
    }
    /// Origin label.
    pub fn origin(self, origin: impl Into<String>) -> Self {
        let origin = origin.into();
        self.with(|o| o.origin = Some(origin))
    }
    /// Guardrail run on the arguments before the tool runs.
    pub fn input_guardrail(self, g: DynGuardrail) -> Self {
        self.with(|o| o.input_guardrails.push(g))
    }
    /// Reconcile hook for a [`ToolEffect::Reconcilable`] tool (overrides `RunTool::reconcile`,
    /// and is the only way to give a plain `nexura_core::Tool` one). After a crash the runner
    /// calls it with the original idempotency key in `ctx.idempotency_key` and the recorded
    /// intent; `Applied(result)` answers the call without running it, `NotApplied` runs it
    /// again, `Unknown` (or an error) pauses the run.
    pub fn reconciler<F, Fut>(self, f: F) -> Self
    where
        F: Fn(RunContext, StepIntent) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<ReconcileResult>> + Send + 'static,
    {
        self.with(|o| o.reconcile = Some(Arc::new(move |c, i| Box::pin(f(c, i)))))
    }
    /// Guardrail run on the result text.
    pub fn output_guardrail(self, g: DynGuardrail) -> Self {
        self.with(|o| o.output_guardrails.push(g))
    }

    /// Tool name.
    pub fn name(&self) -> String {
        self.inner.spec().name
    }
    /// Spec offered to the model.
    pub fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }
    /// Recovery class.
    pub fn effect(&self) -> ToolEffect {
        self.inner.effect()
    }
    /// True unless the tool is pure or idempotent.
    pub fn side_effecting(&self) -> bool {
        !matches!(self.effect(), ToolEffect::Pure | ToolEffect::Idempotent)
    }
    /// Ask the tool whether the call of `intent` was applied before a crash. Errors count as
    /// `Unknown`.
    pub(crate) async fn reconcile(&self, ctx: &RunContext, intent: &StepIntent) -> ReconcileResult {
        let verdict = match &self.opts.reconcile {
            Some(f) => f(ctx.clone(), intent.clone()).await,
            None => self.inner.reconcile(ctx, intent).await,
        };
        verdict.unwrap_or(ReconcileResult::Unknown)
    }
    /// True for the built-in `ask_user` tool.
    pub fn asks_user(&self) -> bool {
        self.opts.asks_user
    }
    /// All tags.
    pub fn tags(&self) -> Vec<String> {
        let mut t = self.inner.tags();
        t.extend(self.opts.tags.iter().cloned());
        t
    }
    /// Origin label.
    pub fn origin_label(&self) -> String {
        self.opts.origin.clone().unwrap_or_else(|| self.inner.origin())
    }

    /// Metadata given to hooks.
    pub fn info(&self) -> ToolInfo {
        ToolInfo {
            name: self.name(),
            origin: self.origin_label(),
            effect: self.effect(),
            requires_approval: self.opts.always_approval || self.inner.requires_approval(),
            tags: self.tags(),
        }
    }

    /// Whether the tool itself (flag or rule) asks for approval for `arguments`.
    pub fn needs_approval(&self, ctx: &RunContext, arguments: &Value) -> bool {
        self.opts.always_approval
            || self.inner.requires_approval()
            || self.opts.approval.as_ref().is_some_and(|r| r(ctx, arguments))
    }

    pub(crate) fn enabled(&self, ctx: &RunContext) -> bool {
        self.opts.enabled.as_ref().is_none_or(|r| r(ctx))
    }

    /// Validate `arguments` against the tool's JSON schema (no coercion; extra keys pass unless
    /// `additionalProperties` is false). `Err` carries the joined messages.
    pub fn validate_arguments(&self, arguments: &Value) -> std::result::Result<(), String> {
        if !arguments.is_object() {
            return Err("arguments must be a JSON object".into());
        }
        let mut schema = self.spec().parameters;
        if let Some(o) = schema.as_object_mut() {
            o.entry("type").or_insert(json!("object"));
        }
        // An explicit `null` for an optional property means "not provided" (what Optional/Option
        // parameters accept), unless the property's schema allows null itself.
        let mut effective = arguments.clone();
        if let (Some(args), Some(props)) = (effective.as_object_mut(), schema.get("properties").and_then(Value::as_object)) {
            let required: Vec<&str> = schema.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let nullable = |p: &Value| match p.get("type") {
                Some(Value::String(t)) => t == "null",
                Some(Value::Array(a)) => a.iter().any(|t| t == "null"),
                _ => true, // no declared type: null passes anyway
            };
            let drop_keys: Vec<String> = args
                .iter()
                .filter(|(k, v)| v.is_null() && !required.contains(&k.as_str()) && props.get(*k).is_some_and(|p| !nullable(p)))
                .map(|(k, _)| k.clone())
                .collect();
            for k in drop_keys {
                args.remove(&k);
            }
        }
        let errors = validate_instance(&schema, &effective, true);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }

    /// Like [`validate_arguments`](Self::validate_arguments) but refuses names the schema does
    /// not declare (used for approval edits).
    pub fn validate_edit(&self, arguments: &Value) -> std::result::Result<(), String> {
        if let (Some(obj), Some(props)) = (arguments.as_object(), self.spec().parameters.get("properties").and_then(Value::as_object)) {
            let unknown: Vec<&str> = obj.keys().filter(|k| !props.contains_key(*k)).map(String::as_str).collect();
            if !unknown.is_empty() {
                return Err(format!("unknown arguments: {}", unknown.join(", ")));
            }
        }
        self.validate_arguments(arguments)
    }

    /// Construction-time checks (retry/cache need pure or idempotent tools, ...).
    pub(crate) fn check(&self) -> Result<()> {
        let name = self.name();
        if name.trim().is_empty() {
            return Err(NexuraError::Validation("tool name must be non-empty".into()));
        }
        if (self.opts.retry.is_some() || self.opts.cache) && self.side_effecting() {
            return Err(NexuraError::Validation(format!(
                "tool '{name}': retry and cache require an effect of pure or idempotent"
            )));
        }
        if let Some(r) = &self.opts.retry {
            r.validate()?;
        }
        if self.opts.timeout.is_some_and(|d| d.is_zero()) {
            return Err(NexuraError::Validation(format!("tool '{name}': timeout must be > 0")));
        }
        Ok(())
    }
}

/// What to do after a tool batch completes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolUseBehavior {
    /// Send the results to the model again (default).
    #[default]
    RunLlmAgain,
    /// The first successful tool result in model order is the final answer.
    StopOnFirstTool,
    /// Like `StopOnFirstTool` but only for the named tools.
    StopAtTools(Vec<String>),
}

struct AskUser;

#[async_trait]
impl RunTool for AskUser {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "ask_user",
            "Ask the human user a question and wait for the answer.",
            json!({"type":"object","properties":{"question":{"type":"string","description":"The question to ask."}},"required":["question"]}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Pure
    }
    fn requires_approval(&self) -> bool {
        true
    }
    async fn call(&self, _arguments: Value, _ctx: &RunContext) -> Result<ToolOutput> {
        Err(NexuraError::ToolExecution {
            tool: "ask_user".into(),
            message: "ask_user pauses the run; supply the answer with Decisions::answer".into(),
        })
    }
}

/// The built-in `ask_user` tool (`Agent::ask_user(true)` adds it).
pub fn ask_user_tool() -> AgentTool {
    let mut t = AgentTool::from_run_tool(Arc::new(AskUser));
    {
        let o = Arc::make_mut(&mut t.opts);
        o.asks_user = true;
        o.always_approval = true;
        o.origin = Some("builtin:ask_user".into());
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::FnTool;

    fn tool() -> AgentTool {
        let t = FnTool::new(
            ToolSpec::new("add", "add", json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})),
            |_, _| async { Ok(ToolOutput::text("x")) },
        );
        AgentTool::from_core(Arc::new(t))
    }

    #[test]
    fn validates_without_coercion() {
        let t = tool();
        assert!(t.validate_arguments(&json!({"a": 1})).is_ok());
        assert_eq!(t.validate_arguments(&json!({"a": "1"})).unwrap_err(), "$.a: expected integer, got string");
        assert!(t.validate_arguments(&json!({})).unwrap_err().contains("missing required property 'a'"));
        assert_eq!(t.validate_edit(&json!({"a": 1, "b": 2})).unwrap_err(), "unknown arguments: b");
    }

    #[test]
    fn retry_requires_pure_effect() {
        assert!(tool().retry(ToolRetry::default()).check().is_err());
        let pure = AgentTool::from_core(Arc::new(
            FnTool::new(ToolSpec::new("p", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("")) })
                .with_effect(ToolEffect::Pure),
        ));
        assert!(pure.clone().retry(ToolRetry::default()).check().is_ok());
        assert!(pure.cache().check().is_ok());
    }

    #[test]
    fn retry_delay_caps() {
        let r = ToolRetry::default();
        assert_eq!(r.delay(1), Duration::from_millis(500));
        assert_eq!(r.delay(2), Duration::from_secs(1));
        assert_eq!(r.delay(10), Duration::from_secs(8));
    }

    #[test]
    fn ask_user_flags() {
        let t = ask_user_tool();
        assert!(t.asks_user());
        assert!(t.needs_approval(&RunContext::new("r", "a"), &json!({})));
        assert_eq!(t.origin_label(), "builtin:ask_user");
    }
}
