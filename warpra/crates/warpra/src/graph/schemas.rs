//! Optional JSON Schemas of a graph (input, output, state, config, context).

use serde_json::Value;

/// JSON Schemas a graph advertises (each is `None` unless supplied at build time).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphSchemas {
    /// Schema of the run input.
    pub input: Option<Value>,
    /// Schema of the run output.
    pub output: Option<Value>,
    /// Schema of the full state.
    pub state: Option<Value>,
    /// Schema of `RunConfig.configurable`.
    pub config: Option<Value>,
    /// Schema of the run context.
    pub context: Option<Value>,
}
