//! # nexura-tools
//!
//! Agent toolkits for Nexura, ported from the Python `nexura-agents` package:
//!
//! * [`openapi`]: an OpenAPI 3.x toolset (one tool per operation, auth schemes, approval for
//!   writes, response truncation);
//! * [`filesystem`]: root-jailed read / write / list / search / edit tools;
//! * [`web`] and [`netpolicy`]: a `web_fetch` tool with SSRF protection and a `web_search` tool
//!   behind [`SearchProvider`];
//! * [`skills`] and [`harness`]: text-only skills with progressive disclosure, todo tools;
//! * [`prompts`]: a versioned prompt registry with digests;
//! * [`tokenizers`]: offline token estimators;
//! * [`diagrams`]: Mermaid diagrams of agents and teams;
//! * [`integration`]: helpers to install all of the above on a `nexura_agents::AgentBuilder`.
//!
//! All network I/O goes through `nexura_core::http::HttpTransport`.

#![deny(missing_docs)]

pub mod diagrams;
pub mod error;
pub mod filesystem;
pub mod harness;
pub mod integration;
pub mod netpolicy;
pub mod openapi;
pub mod prompts;
mod pyjson;
pub mod skills;
pub mod tokenizers;
pub mod web;

pub use diagrams::{agent_mermaid, mermaid_label, team_mermaid, TeamKind};
pub use error::{Result, ToolsError};
pub use filesystem::{validate_path, FsLimits, ScopedFilesystem, SearchHit};
pub use harness::{todo_tools, Harness, TodoItem, TodoStatus, TODO_STATE_KEY};
pub use integration::{to_agent_tool, to_agent_tools, AgentBuilderExt};
pub use netpolicy::{classify_address, redact_headers, AddrClass, DestinationPolicy, PinnedTransport, Resolver, StaticResolver, SystemResolver};
pub use openapi::{ApiAuth, ApiKeyLocation, ApprovalPolicy, Credential, OpenApiDocument, OpenApiOptions, OpenApiTool, OpenApiToolset, OperationSpec, SecurityScheme};
pub use prompts::{FilePromptStore, InMemoryPromptStore, PromptInstructions, PromptRef, PromptRegistry, PromptStore, PromptVersion};
pub use skills::{Skill, SkillFormat, SkillLibrary, SkillSpec, SkillVersion};
pub use tokenizers::{default_token_estimator, CharacterTokenEstimator, HeuristicTokenEstimator, TokenEstimator, WordTokenEstimator};
pub use web::{html_to_text, SearchProvider, SearchResult, StaticSearchProvider, WebFetchConfig, WebFetchTool, WebSearchConfig, WebSearchTool};
