use serde_json::Value;

use super::{Channel, ChannelKind};
use crate::error::GraphError;

/// Holds a value for exactly one superstep (self-clearing).
#[derive(Debug, Clone)]
pub struct EphemeralValue {
    key: String,
    guard: bool,
    value: Option<Value>,
}

impl EphemeralValue {
    /// New channel; with `guard` more than one write per step is an error.
    pub fn new(guard: bool) -> Self {
        EphemeralValue { key: String::new(), guard, value: None }
    }
}

impl Channel for EphemeralValue {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        self.value.clone()
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        if values.is_empty() {
            if self.value.is_some() {
                self.value = None;
                return Ok(true);
            }
            return Ok(false);
        }
        if values.len() > 1 && self.guard {
            return Err(GraphError::InvalidUpdate(format!(
                "At key '{}': EphemeralValue(guard=True) can receive only one value per step. Use guard=False if you want to store any one of multiple values.",
                self.key
            )));
        }
        self.value = values.last().cloned();
        Ok(true)
    }
    fn checkpoint(&self) -> Option<Value> {
        self.value.clone()
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        Box::new(EphemeralValue { key: self.key.clone(), guard: self.guard, value: cp })
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::Ephemeral
    }
}

/// A value that is kept in memory only: never checkpointed, stripped from saved writes.
#[derive(Debug, Clone)]
pub struct UntrackedValue {
    key: String,
    guard: bool,
    value: Option<Value>,
}

impl UntrackedValue {
    /// New channel; with `guard` more than one write per step is an error.
    pub fn new(guard: bool) -> Self {
        UntrackedValue { key: String::new(), guard, value: None }
    }
}

impl Channel for UntrackedValue {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        self.value.clone()
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        if values.is_empty() {
            return Ok(false);
        }
        if values.len() > 1 && self.guard {
            return Err(GraphError::InvalidUpdate(format!(
                "At key '{}': UntrackedValue(guard=True) can receive only one value per step. Use guard=False if you want to store any one of multiple values.",
                self.key
            )));
        }
        self.value = values.last().cloned();
        Ok(true)
    }
    fn checkpoint(&self) -> Option<Value> {
        None
    }
    fn restore(&self, _cp: Option<Value>) -> Box<dyn Channel> {
        Box::new(UntrackedValue { key: self.key.clone(), guard: self.guard, value: None })
    }
    fn box_clone(&self) -> Box<dyn Channel> {
        Box::new(self.clone())
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::Untracked
    }
    fn is_untracked(&self) -> bool {
        true
    }
}

/// Accepts any number of (assumed equal) writers; clears itself like [`EphemeralValue`].
#[derive(Debug, Clone, Default)]
pub struct AnyValue {
    key: String,
    value: Option<Value>,
}

impl AnyValue {
    /// New channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for AnyValue {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        self.value.clone()
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        match values.last() {
            None => {
                if self.value.is_some() {
                    self.value = None;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Some(v) => {
                self.value = Some(v.clone());
                Ok(true)
            }
        }
    }
    fn checkpoint(&self) -> Option<Value> {
        self.value.clone()
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        Box::new(AnyValue { key: self.key.clone(), value: cp })
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::AnyValue
    }
}
