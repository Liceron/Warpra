//! # nexura-agents
//!
//! Rust port of the Nexura agent SDK core: [`Agent`], [`Runner`], tools, handoffs, guardrails,
//! hooks, human-in-the-loop approvals ([`RunInterruption`], [`Decisions`]), sessions, history
//! processors, teams (sequential, parallel, loop, group chat, router, supervisor; with signed
//! whole-team interruptions), durable runs with crash recovery ([`durable`]) and long-term
//! [`memory`], and conservative context selection ([`ContextPolicy`], [`ContextSelector`]). See the README for the feature matrix and the list of what is
//! not implemented yet.

#![warn(missing_docs)]

pub mod agent;
pub mod checkpoint;
pub mod context;
pub mod diagrams;
pub mod durable;
pub mod events;
pub mod guardrails;
pub mod guardrails_builtin;
pub mod handoff;
pub mod history;
pub mod hooks;
pub mod interruption;
pub mod json_schema;
pub mod limits;
pub mod memory;
pub mod partial;
pub mod policy;
pub mod run_budget;
pub mod runner;
pub mod session;
pub mod session_sqlite;
pub mod stream_guard;
pub mod teams;
pub mod tool;
pub mod verdict_journal;

pub use agent::{output_validator_fn, Agent, AgentBuilder, DynOutputValidator, Instructions, OutputValidator};
pub use checkpoint::{ApprovalStore, CheckpointStore, InMemoryCheckpointStore};
pub use context::{
    bound_logs, compact_table, inspect_item_invariants, project_json, scrub_preview, ContextBundle, ContextContent, ContextDecisionRecord, ContextError,
    ContextItem, ContextItemRecord, ContextOverflowError, ContextPolicy, ContextSelector, CustomEvent, HeuristicTokenEstimator, ItemType, OverflowStrategy,
    RunContext, SelectScope, SelectionStatus, TokenEstimator,
};
pub use events::{RunEvent, RunEventType};
pub use guardrails::{guardrail_fn, guardrail_sync, DynGuardrail, GuardValue, Guardrail, GuardrailResult};
pub use handoff::Handoff;
pub use history::{
    compact_context, fit_token_budget, history_fn, keep_last_turns, summarize_older_turns, CompactOptions, HistoryProcessor, OnSummaryError, SummarizeOptions,
};
pub use hooks::{active_hooks, default_hooks, default_hooks_locked, effective_hooks, scoped, set_default_hooks, ComposedHooks, DynHooks, Hooks, ToolInfo};
pub use interruption::{Approval, ApproveSpec, Decisions, RunInterruption};
pub use durable::{
    DurableConfig, ExecutionStore, InMemoryExecutionStore, OnUncertain, RecoverOptions, ResolvedOutcome, SqliteCheckpointStore, SqliteExecutionStore,
};
pub use limits::{ModelSettings, UsageLimits};
pub use memory::{InMemoryMemoryStore, Memory, MemoryRecord, MemoryScope, MemoryStore, SqliteMemoryStore};
pub use policy::{PolicyAction, PolicyRule, PolicyRules};
pub use run_budget::{BudgetScope, DispatchFrame, InMemoryRunBudget, RunBudget};
pub use runner::{Input, InputPart, RunConfig, RunResult, RunStatus, Runner, RunnerBuilder, UnknownToolPolicy};
pub use session::{DynSessionStore, InMemorySessionStore, JsonFileSessionStore, SessionSnapshot, SessionStore};
pub use session_sqlite::SqliteSessionStore;
pub use stream_guard::{StreamGuard, StreamGuardMode};
pub use verdict_journal::{journaled_guardrail, JournalSpec};
pub use tool::{ask_user_tool, AgentTool, OnTimeout, RunTool, ToolRetry, ToolUseBehavior};
