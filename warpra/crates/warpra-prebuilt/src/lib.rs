//! Prebuilt graph components for `warpra`: [`create_react_agent`], [`ToolNode`],
//! [`tools_condition`] and [`ValidationNode`].
//!
//! Messages are `nexura_core::Message` JSON objects; the state is `{"messages": [...]}` with the
//! `add_messages` reducer (plus `structured_response` when a response format is configured).

#![warn(missing_docs)]

mod agent;
mod condition;
pub mod schema;
mod tool_node;
mod validation;

pub use agent::{create_react_agent, hook, AgentOptions, AgentVersion, Hook, Prompt, PromptFn, ResponseFormat};
pub use condition::{tools_condition, tools_condition_with_key, ConditionError};
pub use tool_node::{command_output, emit_output_delta, injected_store, ErrorHandler, HandleToolErrors, ToolNode, RETURN_DIRECT_TAG, TOOL_CALL_WITH_CONTEXT};
pub use validation::{FormatError, ValidationNode};
