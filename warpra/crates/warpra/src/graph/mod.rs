//! Graph construction: [`StateGraph`], reducers, `add_messages` and Mermaid export.

pub mod draw;
mod schemas;
pub mod message;
pub mod reducers;
mod state;

pub use message::{add_messages, ensure_message_ids, message_channel, remove_message, REMOVE_ALL_MESSAGES};
pub use schemas::GraphSchemas;
pub use state::{boxed, CompileOpts, NodeOpts, StateGraph};
