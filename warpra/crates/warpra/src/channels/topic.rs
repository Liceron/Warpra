use serde_json::Value;

use super::{Channel, ChannelKind};
use crate::error::GraphError;

/// A pub/sub list of values. Non-accumulating topics are a one-superstep mailbox.
#[derive(Debug, Clone, Default)]
pub struct Topic {
    key: String,
    accumulate: bool,
    values: Vec<Value>,
}

impl Topic {
    /// New topic; with `accumulate` the values persist across supersteps.
    pub fn new(accumulate: bool) -> Self {
        Topic { key: String::new(), accumulate, values: Vec::new() }
    }
}

impl Channel for Topic {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        if self.values.is_empty() { None } else { Some(Value::Array(self.values.clone())) }
    }
    fn is_available(&self) -> bool {
        !self.values.is_empty()
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        let mut updated = false;
        if !self.accumulate {
            updated = !self.values.is_empty();
            self.values.clear();
        }
        for v in values {
            match v {
                Value::Array(a) => {
                    if !a.is_empty() {
                        updated = true;
                    }
                    self.values.extend(a.iter().cloned());
                }
                other => {
                    updated = true;
                    self.values.push(other.clone());
                }
            }
        }
        Ok(updated)
    }
    fn checkpoint(&self) -> Option<Value> {
        Some(Value::Array(self.values.clone()))
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        let values = match cp {
            Some(Value::Array(a)) => {
                // legacy tuple form: [marker, [values]]
                if a.len() == 2 && a[1].is_array() && !a[0].is_object() && !a[0].is_array() {
                    a[1].as_array().cloned().unwrap_or_default()
                } else {
                    a
                }
            }
            _ => Vec::new(),
        };
        Box::new(Topic { key: self.key.clone(), accumulate: self.accumulate, values })
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::Topic
    }
}
