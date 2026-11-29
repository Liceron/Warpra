//! Channels: the per-key state containers of the Pregel engine.
//!
//! `MISSING` (an empty channel) is modelled as `Option::None`; a stored JSON `null` is `Some(Value::Null)`.

mod barrier;
mod binop;
mod ephemeral;
mod last_value;
mod topic;

pub use barrier::NamedBarrierValue;
pub use binop::{BinaryOperatorAggregate, Reducer};
pub use ephemeral::{AnyValue, EphemeralValue, UntrackedValue};
pub use last_value::{LastValue, LastValueAfterFinish};
pub use topic::Topic;

use serde_json::Value;

use crate::error::GraphError;

/// Kind tag used to compare channel definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelKind {
    /// [`LastValue`].
    LastValue,
    /// [`LastValueAfterFinish`].
    LastValueAfterFinish,
    /// [`Topic`].
    Topic,
    /// [`BinaryOperatorAggregate`].
    BinaryOperatorAggregate,
    /// [`EphemeralValue`].
    Ephemeral,
    /// [`NamedBarrierValue`].
    NamedBarrier,
    /// [`UntrackedValue`].
    Untracked,
    /// [`AnyValue`].
    AnyValue,
}

/// The channel contract (spec 2.1).
pub trait Channel: Send + Sync + 'static {
    /// Channel name (used in error messages).
    fn key(&self) -> &str;
    /// Set the channel name.
    fn set_key(&mut self, key: String);
    /// Current value, or `None` when empty.
    fn get(&self) -> Option<Value>;
    /// Whether `get()` would succeed.
    fn is_available(&self) -> bool {
        self.get().is_some()
    }
    /// Apply all writes of a superstep; returns true when the channel changed (version bump).
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError>;
    /// Called on a channel that triggered a task. Returns true when it changed.
    fn consume(&mut self) -> bool {
        false
    }
    /// Called when the graph is about to go quiescent. Returns true when it changed.
    fn finish(&mut self) -> bool {
        false
    }
    /// Serialisable snapshot; `None` = not persisted.
    fn checkpoint(&self) -> Option<Value>;
    /// A new empty instance with the same configuration, restored from `cp`.
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel>;
    /// Copy of this channel including its current value.
    fn box_clone(&self) -> Box<dyn Channel> {
        self.restore(self.checkpoint())
    }
    /// Kind tag.
    fn kind(&self) -> ChannelKind;
    /// True when the channel is never persisted (writes to it are stripped from saved writes).
    fn is_untracked(&self) -> bool {
        false
    }
    /// Hook run on writes before they are persisted / applied (assigns message ids).
    fn prepare_write(&self, _value: &mut Value) {}
}

/// Collection of channels keyed by name.
pub type ChannelMap = indexmap::IndexMap<String, Box<dyn Channel>>;

/// Clone every channel (a `fresh` snapshot).
pub fn clone_channels(m: &ChannelMap) -> ChannelMap {
    m.iter().map(|(k, c)| (k.clone(), c.box_clone())).collect()
}

/// Restore channels from a checkpoint's `channel_values` using `specs` as factories.
pub fn channels_from_checkpoint(specs: &ChannelMap, values: &std::collections::BTreeMap<String, Value>) -> ChannelMap {
    specs.iter().map(|(k, spec)| (k.clone(), spec.restore(values.get(k).cloned()))).collect()
}

/// `read_channels`: a single key yields the bare value (or `Null`), several keys an object of available keys.
pub fn read_channels(channels: &ChannelMap, keys: &crate::types::Keys) -> Value {
    match keys {
        crate::types::Keys::One(k) => channels.get(k).and_then(|c| c.get()).unwrap_or(Value::Null),
        crate::types::Keys::Many(ks) => {
            let mut m = serde_json::Map::new();
            for k in ks {
                if let Some(v) = channels.get(k).and_then(|c| c.get()) {
                    m.insert(k.clone(), v);
                }
            }
            Value::Object(m)
        }
    }
}

#[cfg(test)]
mod tests;
