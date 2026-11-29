//! `Agent`: an immutable-by-convention definition (instructions, model, tools, handoffs,
//! output schema, guardrails, hooks) built with [`AgentBuilder`].

use std::collections::HashSet;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::future::BoxFuture;
use nexura_core::canonical::{canonical_digest, sha256_hex};
use nexura_core::{ChatModel, NexuraError, Result, Tool, ToolOutput, ToolSpec};
use parking_lot::RwLock;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use crate::context::{ContextPolicy, ContextSelector, RunContext};
use crate::guardrails::DynGuardrail;
use crate::handoff::Handoff;
use crate::history::DynHistoryProcessor;
use crate::hooks::DynHooks;
use crate::json_schema::{check_schema, json_dumps_py};
use crate::limits::ModelSettings;
use crate::memory::Memory;
use crate::stream_guard::StreamGuard;
use crate::runner::{RunConfig, RunStatus, Runner};
use crate::tool::{ask_user_tool, AgentTool, RunTool, ToolUseBehavior};

/// Validates (and may rewrite) the final output; `Err(ModelRetry(msg))` asks the model to answer
/// again within the `output_retries` budget.
#[async_trait]
pub trait OutputValidator: Send + Sync {
    /// Check `output` (the parsed value, or the text as a JSON string).
    async fn validate(&self, ctx: &RunContext, output: Value) -> Result<Value>;
}

/// Shared validator handle.
pub type DynOutputValidator = Arc<dyn OutputValidator>;

struct FnValidator<F>(F);

#[async_trait]
impl<F> OutputValidator for FnValidator<F>
where
    F: Fn(RunContext, Value) -> BoxFuture<'static, Result<Value>> + Send + Sync,
{
    async fn validate(&self, ctx: &RunContext, output: Value) -> Result<Value> {
        (self.0)(ctx.clone(), output).await
    }
}

/// Build an output validator from an async closure.
pub fn output_validator_fn<F, Fut>(f: F) -> DynOutputValidator
where
    F: Fn(RunContext, Value) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value>> + Send + 'static,
{
    Arc::new(FnValidator(move |c, v| Box::pin(f(c, v)) as BoxFuture<'static, _>))
}

/// Agent instructions: static text or a closure of the run context.
#[derive(Clone)]
pub enum Instructions {
    /// Fixed text.
    Static(String),
    /// Rendered per run (and per handoff target).
    Dynamic(Arc<dyn Fn(&RunContext) -> String + Send + Sync>),
}

/// `prepare_tools(ctx, enabled_tools) -> tools to offer` (must be a subset, no duplicates).
pub type PrepareTools = Arc<dyn Fn(&RunContext, Vec<AgentTool>) -> Vec<AgentTool> + Send + Sync>;
pub(crate) type OutputCheck = Arc<dyn Fn(&Value) -> std::result::Result<(), String> + Send + Sync>;

/// All configuration of an agent.
#[derive(Clone)]
pub struct AgentConfig {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) instructions: Instructions,
    pub(crate) model: Option<Arc<dyn ChatModel>>,
    pub(crate) tools: Vec<AgentTool>,
    pub(crate) handoffs: Vec<Handoff>,
    pub(crate) max_turns: u32,
    pub(crate) max_tool_calls: u32,
    pub(crate) timeout: Option<Duration>,
    pub(crate) output_schema: Option<Value>,
    pub(crate) output_name: String,
    pub(crate) output_check: Option<OutputCheck>,
    pub(crate) output_retries: u32,
    pub(crate) input_guardrails: Vec<DynGuardrail>,
    pub(crate) output_guardrails: Vec<DynGuardrail>,
    pub(crate) parallel_tool_calls: bool,
    pub(crate) max_handoffs: u32,
    pub(crate) history_processors: Vec<DynHistoryProcessor>,
    pub(crate) prepare_tools: Option<PrepareTools>,
    pub(crate) model_settings: ModelSettings,
    pub(crate) tool_use_behavior: ToolUseBehavior,
    pub(crate) output_validators: Vec<DynOutputValidator>,
    pub(crate) reset_tool_choice: bool,
    pub(crate) ask_user: bool,
    pub(crate) hooks: Vec<DynHooks>,
    pub(crate) memory: Option<Memory>,
    pub(crate) context_selector: Option<ContextSelector>,
    pub(crate) stream_guard: StreamGuard,
}

/// Builder for [`Agent`]; `build()` validates eagerly.
#[derive(Clone)]
pub struct AgentBuilder {
    cfg: AgentConfig,
}

impl AgentBuilder {
    fn new(name: impl Into<String>) -> Self {
        Self {
            cfg: AgentConfig {
                name: name.into(),
                description: String::new(),
                instructions: Instructions::Static(String::new()),
                model: None,
                tools: Vec::new(),
                handoffs: Vec::new(),
                max_turns: 10,
                max_tool_calls: 20,
                timeout: None,
                output_schema: None,
                output_name: "output".into(),
                output_check: None,
                output_retries: 1,
                input_guardrails: Vec::new(),
                output_guardrails: Vec::new(),
                parallel_tool_calls: false,
                max_handoffs: 10,
                history_processors: Vec::new(),
                prepare_tools: None,
                model_settings: ModelSettings::default(),
                tool_use_behavior: ToolUseBehavior::RunLlmAgain,
                output_validators: Vec::new(),
                reset_tool_choice: true,
                ask_user: false,
                hooks: Vec::new(),
                memory: None,
                context_selector: None,
                stream_guard: StreamGuard::default(),
            },
        }
    }

    /// How streamed reply text meets the agent's output guardrails: a [`StreamGuardMode`](crate::stream_guard::StreamGuardMode)
    /// or a full [`StreamGuard`] (window sizes). Default `auto`. Validated by `build()`.
    pub fn stream_guard(mut self, guard: impl Into<StreamGuard>) -> Self {
        self.cfg.stream_guard = guard.into();
        self
    }

    /// Short description (used by handoffs and `as_tool`).
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.cfg.description = d.into();
        self
    }
    /// Static instructions (system prompt).
    pub fn instructions(mut self, text: impl Into<String>) -> Self {
        self.cfg.instructions = Instructions::Static(text.into());
        self
    }
    /// Instructions computed from the run context.
    pub fn instructions_fn(mut self, f: impl Fn(&RunContext) -> String + Send + Sync + 'static) -> Self {
        self.cfg.instructions = Instructions::Dynamic(Arc::new(f));
        self
    }
    /// The chat model (required).
    pub fn model(mut self, m: Arc<dyn ChatModel>) -> Self {
        self.cfg.model = Some(m);
        self
    }
    /// Add a `nexura_core::Tool`.
    pub fn tool(mut self, t: Arc<dyn Tool>) -> Self {
        self.cfg.tools.push(AgentTool::from_core(t));
        self
    }
    /// Add a configured tool (approval rule, timeout, retry, guardrails ...).
    pub fn agent_tool(mut self, t: AgentTool) -> Self {
        self.cfg.tools.push(t);
        self
    }
    /// Add a context-aware tool.
    pub fn run_tool(mut self, t: Arc<dyn RunTool>) -> Self {
        self.cfg.tools.push(AgentTool::from_run_tool(t));
        self
    }
    /// Add several `Tool`s.
    pub fn tools(mut self, ts: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        self.cfg.tools.extend(ts.into_iter().map(AgentTool::from_core));
        self
    }
    /// Add a handoff.
    pub fn handoff(mut self, h: Handoff) -> Self {
        self.cfg.handoffs.push(h);
        self
    }
    /// Add a default handoff to `agent`.
    pub fn handoff_to(self, agent: &Agent) -> Self {
        self.handoff(Handoff::to(agent))
    }
    /// Maximum model turns (across all agents of a run; the starting agent's value applies).
    pub fn max_turns(mut self, n: u32) -> Self {
        self.cfg.max_turns = n;
        self
    }
    /// Maximum tool calls per run.
    pub fn max_tool_calls(mut self, n: u32) -> Self {
        self.cfg.max_tool_calls = n;
        self
    }
    /// Maximum handoffs per run.
    pub fn max_handoffs(mut self, n: u32) -> Self {
        self.cfg.max_handoffs = n;
        self
    }
    /// Overall run timeout.
    pub fn timeout(mut self, d: Duration) -> Self {
        self.cfg.timeout = Some(d);
        self
    }
    /// Structured output via a JSON schema (supported keyword subset, checked at build).
    pub fn output_schema(mut self, schema: Value) -> Self {
        self.cfg.output_schema = Some(schema);
        self
    }
    /// Structured output validated as the Rust type `T` as well as the schema. Read it back with
    /// [`RunResult::output_as`](crate::RunResult::output_as).
    pub fn output<T: DeserializeOwned + 'static>(mut self, schema: Value) -> Self {
        let full = std::any::type_name::<T>();
        let short = full.rsplit("::").next().unwrap_or(full).to_string();
        self.cfg.output_schema = Some(schema);
        self.cfg.output_name = short.clone();
        self.cfg.output_check = Some(Arc::new(move |v| {
            serde_json::from_value::<T>(v.clone())
                .map(|_| ())
                .map_err(|e| format!("1 validation error for {short}\n(root): {e} [type=value_error]"))
        }));
        self
    }
    /// How many times the model may retry an invalid structured answer (default 1).
    pub fn output_retries(mut self, n: u32) -> Self {
        self.cfg.output_retries = n;
        self
    }
    /// Input guardrail (starting agent only).
    pub fn input_guardrail(mut self, g: DynGuardrail) -> Self {
        self.cfg.input_guardrails.push(g);
        self
    }
    /// Output guardrail.
    pub fn output_guardrail(mut self, g: DynGuardrail) -> Self {
        self.cfg.output_guardrails.push(g);
        self
    }
    /// Output validator.
    pub fn output_validator(mut self, v: DynOutputValidator) -> Self {
        self.cfg.output_validators.push(v);
        self
    }
    /// Lifecycle hooks for this agent (composed after the runner's hooks).
    pub fn hooks(mut self, h: DynHooks) -> Self {
        self.cfg.hooks.push(h);
        self
    }
    /// Run a tool batch concurrently.
    pub fn parallel_tool_calls(mut self, on: bool) -> Self {
        self.cfg.parallel_tool_calls = on;
        self
    }
    /// What happens after a tool batch.
    pub fn tool_use_behavior(mut self, b: ToolUseBehavior) -> Self {
        self.cfg.tool_use_behavior = b;
        self
    }
    /// Model settings.
    pub fn model_settings(mut self, s: ModelSettings) -> Self {
        self.cfg.model_settings = s;
        self
    }
    /// Reset `tool_choice` to auto after a tool was called in the current user turn (default true).
    pub fn reset_tool_choice(mut self, on: bool) -> Self {
        self.cfg.reset_tool_choice = on;
        self
    }
    /// Attach long-term [`Memory`]: recall at run start, `remember` / `recall` tools and the
    /// extraction hook. Memory tools are offered after the agent's own tools.
    pub fn memory(mut self, m: Memory) -> Self {
        self.cfg.memory = Some(m);
        self
    }
    /// Apply a [`ContextPolicy`] before every model call (after history processors and the
    /// memory block): the transcript is passed through [`ContextSelector::select_messages`], the
    /// result replaces the request messages and the decision record is emitted as a custom run
    /// event named `context_decision`. The stored transcript is never changed. A disabled
    /// policy (the default) only records a bypass.
    pub fn context_policy(mut self, policy: ContextPolicy) -> Self {
        self.cfg.context_selector = Some(ContextSelector::new(policy));
        self
    }
    /// Like [`context_policy`](Self::context_policy) with a custom selector (token estimator).
    pub fn context_selector(mut self, selector: ContextSelector) -> Self {
        self.cfg.context_selector = Some(selector);
        self
    }
    /// Add the built-in `ask_user` tool.
    pub fn ask_user(mut self, on: bool) -> Self {
        self.cfg.ask_user = on;
        self
    }
    /// Add a history processor.
    pub fn history_processor(mut self, p: DynHistoryProcessor) -> Self {
        self.cfg.history_processors.push(p);
        self
    }
    /// Per-call tool filtering/reordering.
    pub fn prepare_tools(mut self, f: impl Fn(&RunContext, Vec<AgentTool>) -> Vec<AgentTool> + Send + Sync + 'static) -> Self {
        self.cfg.prepare_tools = Some(Arc::new(f));
        self
    }

    /// Validate and build.
    pub fn build(self) -> Result<Agent> {
        let c = &self.cfg;
        let bad = |m: String| Err(NexuraError::Validation(m));
        if c.name.trim().is_empty() {
            return bad("Agent name must be a non-empty string.".into());
        }
        if c.model.is_none() {
            return bad(format!("Agent '{}' needs a model.", c.name));
        }
        if c.max_turns < 1 {
            return bad("max_turns must be an integer >= 1.".into());
        }
        if c.timeout.is_some_and(|d| d.is_zero()) {
            return bad("timeout must be a positive number.".into());
        }
        if let Some(s) = &c.output_schema {
            check_schema(s)?;
        }
        c.model_settings.validate()?;
        c.stream_guard.validate()?;
        let mut cfg = self.cfg;
        cfg.name = cfg.name.trim().to_string();
        let agent = Agent { inner: Arc::new(AgentInner { cfg, added: RwLock::new(Vec::new()) }) };
        agent.validate()?;
        Ok(agent)
    }
}

struct AgentInner {
    cfg: AgentConfig,
    added: RwLock<Vec<Handoff>>,
}

/// A configured agent. Cheap to clone (shared); build with [`Agent::builder`].
///
/// Handoff graphs may contain cycles (A hands to B, B back to A); the `Arc`s then keep each
/// other alive for the life of the process, which is the intended lifetime of agent definitions.
#[derive(Clone)]
pub struct Agent {
    inner: Arc<AgentInner>,
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Agent").field("name", &self.name()).finish()
    }
}

impl PartialEq for Agent {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Agent {
    /// Start building an agent.
    pub fn builder(name: impl Into<String>) -> AgentBuilder {
        AgentBuilder::new(name)
    }

    /// A builder pre-filled with this agent's configuration (the handoffs added later with
    /// [`add_handoffs`](Self::add_handoffs) are included).
    pub fn to_builder(&self) -> AgentBuilder {
        let mut cfg = self.inner.cfg.clone();
        cfg.handoffs = self.handoffs();
        AgentBuilder { cfg }
    }

    /// A Mermaid `flowchart` of this agent, everything it hands off to and (with `include_tools`)
    /// its tools; see [`diagrams`](crate::diagrams).
    pub fn to_mermaid(&self, include_tools: bool) -> String {
        crate::diagrams::agent_mermaid(self, include_tools)
    }

    /// Re-validated copy with overrides applied by `f` (same model object).
    pub fn clone_with(&self, f: impl FnOnce(AgentBuilder) -> AgentBuilder) -> Result<Agent> {
        f(self.to_builder()).build()
    }

    pub(crate) fn cfg(&self) -> &AgentConfig {
        &self.inner.cfg
    }

    /// Agent name.
    pub fn name(&self) -> String {
        self.inner.cfg.name.clone()
    }
    /// Agent description.
    pub fn description(&self) -> String {
        self.inner.cfg.description.clone()
    }
    /// The chat model.
    pub fn model(&self) -> Arc<dyn ChatModel> {
        self.inner.cfg.model.clone().expect("validated at build")
    }
    /// All tools: user tools, the memory tools (when a [`Memory`] with tools is attached), then
    /// the built-in `ask_user`.
    pub fn tools(&self) -> Vec<AgentTool> {
        let mut t = self.inner.cfg.tools.clone();
        if let Some(m) = self.inner.cfg.memory.as_ref().filter(|m| m.tools_enabled()) {
            t.extend(m.build_tools());
        }
        if self.inner.cfg.ask_user {
            t.push(ask_user_tool());
        }
        t
    }
    /// The stream guard settings.
    pub fn stream_guard(&self) -> StreamGuard {
        self.inner.cfg.stream_guard.clone()
    }
    /// Maximum model turns per run.
    pub fn max_turns(&self) -> u32 {
        self.inner.cfg.max_turns
    }
    /// Maximum tool calls per run.
    pub fn max_tool_calls(&self) -> u32 {
        self.inner.cfg.max_tool_calls
    }
    /// The agent's own model settings (the runner's are merged under them at run time).
    pub fn model_settings(&self) -> ModelSettings {
        self.inner.cfg.model_settings.clone()
    }
    /// The raw instructions as configured (static text or the per-run closure), before the
    /// output-schema suffix that [`render_instructions`](Self::render_instructions) may add.
    pub fn instructions(&self) -> Instructions {
        self.inner.cfg.instructions.clone()
    }
    /// The context selector applied before each model call, if any.
    pub fn context_selector(&self) -> Option<ContextSelector> {
        self.inner.cfg.context_selector.clone()
    }
    /// The attached long-term memory, if any.
    pub fn memory(&self) -> Option<Memory> {
        self.inner.cfg.memory.clone()
    }
    /// Look up a tool by name.
    pub fn tool_named(&self, name: &str) -> Option<AgentTool> {
        self.tools().into_iter().find(|t| t.name() == name)
    }
    /// All handoffs (configured plus added).
    pub fn handoffs(&self) -> Vec<Handoff> {
        let mut h = self.inner.cfg.handoffs.clone();
        h.extend(self.inner.added.read().iter().cloned());
        h
    }
    /// Look up a handoff by tool name.
    pub fn handoff_named(&self, tool_name: &str) -> Option<Handoff> {
        self.handoffs().into_iter().find(|h| h.name() == tool_name)
    }
    /// The structured output schema, if any.
    pub fn output_schema(&self) -> Option<&Value> {
        self.inner.cfg.output_schema.as_ref()
    }
    /// Schema passed natively to the model: only when the model supports structured output and
    /// the agent has no tools or handoffs; otherwise the schema goes into the prompt.
    pub fn native_output_schema(&self) -> Option<Value> {
        let s = self.output_schema()?;
        let caps = self.model().capabilities();
        (caps.can_structured_output && self.tools().is_empty() && self.handoffs().is_empty()).then(|| s.clone())
    }

    /// Add handoffs after construction (to build cycles). Atomic: on error nothing is added.
    pub fn add_handoffs(&self, targets: impl IntoIterator<Item = Handoff>) -> Result<()> {
        let new: Vec<Handoff> = targets.into_iter().collect();
        let mut added = self.inner.added.write();
        let mut all = self.inner.cfg.handoffs.clone();
        all.extend(added.iter().cloned());
        all.extend(new.iter().cloned());
        self.check_handoffs(&all)?;
        added.extend(new);
        Ok(())
    }

    fn check_handoffs(&self, all: &[Handoff]) -> Result<()> {
        let tool_names: HashSet<String> = self.tools().iter().map(AgentTool::name).collect();
        let mut seen: Vec<(String, Agent)> = Vec::new();
        for h in all {
            let n = h.name();
            if tool_names.contains(&n) || seen.iter().any(|(s, _)| *s == n) {
                return Err(NexuraError::Validation(format!(
                    "Handoff tool name '{n}' collides with another tool or handoff in agent '{}'.",
                    self.name()
                )));
            }
            if let Some((_, other)) = seen.iter().find(|(_, a)| a.name() == h.agent.name()) {
                if *other != h.agent {
                    return Err(NexuraError::Validation(format!(
                        "Agent '{}' has two different handoff targets named '{}'; approvals resume by agent name.",
                        self.name(),
                        h.agent.name()
                    )));
                }
            }
            seen.push((n, h.agent.clone()));
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        let tools = self.tools();
        let mut names = HashSet::new();
        for t in &tools {
            t.check()?;
            let n = t.name();
            if !names.insert(n.clone()) {
                return Err(NexuraError::Validation(format!("Duplicate tool name registered in agent '{}': '{n}'", self.name())));
            }
        }
        self.check_handoffs(&self.inner.cfg.handoffs)?;
        if let ToolUseBehavior::StopAtTools(list) = &self.inner.cfg.tool_use_behavior {
            if list.is_empty() {
                return Err(NexuraError::Validation("StopAtTools needs a non-empty list of tool names.".into()));
            }
            for n in list {
                if !names.contains(n) {
                    return Err(NexuraError::Validation(format!("StopAtTools names unknown tool '{n}' in agent '{}'.", self.name())));
                }
            }
        }
        Ok(())
    }

    /// Render the system prompt (including the structured-output suffix).
    pub fn render_instructions(&self, ctx: &RunContext) -> String {
        let raw = match &self.inner.cfg.instructions {
            Instructions::Static(s) => s.clone(),
            Instructions::Dynamic(f) => f(ctx),
        };
        let text = raw.trim().to_string();
        let Some(schema) = self.output_schema() else { return text };
        let noun = if schema.get("type").and_then(Value::as_str) == Some("object") { "JSON object" } else { "JSON value" };
        let out = if self.native_output_schema().is_some() {
            format!("{text}\n\nRespond with only a {noun} (no prose, no code fences) that conforms to the required output schema.")
        } else {
            format!("{text}\n\nRespond with only a {noun} (no prose, no code fences) matching this JSON schema:\n{}", json_dumps_py(schema))
        };
        out.trim().to_string()
    }

    /// `sha256:<hex>` digest of the behaviour-defining configuration (name, instructions,
    /// tools with schemas and effects, handoffs, output schema). Models and limits are excluded.
    pub fn definition_digest(&self) -> Result<String> {
        let instructions = match &self.inner.cfg.instructions {
            Instructions::Static(s) => format!("sha256:{}", sha256_hex(s.as_bytes())),
            Instructions::Dynamic(_) => "callable:closure".to_string(),
        };
        let mut tools: Vec<(String, Value)> = self
            .tools()
            .iter()
            .map(|t| {
                let spec = t.spec();
                (spec.name.clone(), json!({"name": spec.name, "parameters": spec.parameters, "effect": t.effect()}))
            })
            .collect();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        let mut handoffs: Vec<(String, String)> = self.handoffs().iter().map(|h| (h.name(), h.agent.name())).collect();
        handoffs.sort();
        let payload = json!({
            "name": self.name(),
            "instructions": instructions,
            "tools": tools.into_iter().map(|t| t.1).collect::<Vec<_>>(),
            "handoffs": handoffs.into_iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(),
            "output_schema": self.output_schema(),
        });
        Ok(format!("sha256:{}", canonical_digest(&payload)?))
    }

    /// Expose this agent as a tool taking `{request: string}`. `runner` defaults to
    /// `Runner::new()`. A sub-run that pauses for approval fails the tool call.
    pub fn as_tool(&self, name: Option<&str>, description: Option<&str>, runner: Option<Runner>) -> AgentTool {
        let tool_name = name.map(str::to_string).unwrap_or_else(|| self.name().to_lowercase().replace(' ', "_"));
        let desc = description
            .map(str::to_string)
            .unwrap_or_else(|| if self.description().is_empty() { format!("Ask the {} agent.", self.name()) } else { self.description() });
        let t = AgentAsTool { agent: self.clone(), name: tool_name, description: desc, runner: runner.unwrap_or_default() };
        let origin = format!("agent:{}", self.name());
        AgentTool::from_run_tool(Arc::new(t)).origin(origin)
    }
}

struct AgentAsTool {
    agent: Agent,
    name: String,
    description: String,
    runner: Runner,
}

#[async_trait]
impl RunTool for AgentAsTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            self.name.clone(),
            self.description.clone(),
            json!({"type":"object","properties":{"request":{"type":"string","description":"What to ask the agent."}},"required":["request"]}),
        )
    }
    async fn call(&self, arguments: Value, ctx: &RunContext) -> Result<ToolOutput> {
        let request = arguments.get("request").and_then(Value::as_str).unwrap_or_default().to_string();
        let cfg = RunConfig { deps: ctx.deps_arc(), exec: ctx.exec.child(), ..Default::default() };
        let result = self.runner.run_with(&self.agent, request, cfg).await?;
        ctx.add_usage(result.usage.clone());
        let used: Vec<String> = result
            .events
            .iter()
            .filter(|e| e.kind == crate::events::RunEventType::ToolStarted)
            .filter_map(|e| e.data.get("tool_name").and_then(Value::as_str).map(str::to_string))
            .collect();
        ctx.emit("nexura.subagent_tools", json!({"agent": self.agent.name(), "tools": used}))?;
        match result.status {
            RunStatus::Paused => {
                let names: Vec<String> = result.interruption.as_ref().map(|i| i.pending.iter().map(|c| c.name.clone()).collect()).unwrap_or_default();
                Err(NexuraError::ToolExecution {
                    tool: self.name.clone(),
                    message: format!(
                        "Agent '{}' stopped before {}: these actions need human approval, which cannot be given inside another agent's tool call. Nothing after the pause ran.",
                        self.agent.name(),
                        names.join(", ")
                    ),
                })
            }
            RunStatus::Cancelled => Err(NexuraError::Cancelled),
            _ => Ok(ToolOutput::json(result.output)),
        }
    }
}
