use serde_json::Value;

use super::{Channel, ChannelKind};
use crate::error::GraphError;

/// Stores the last value written; errors when written more than once per step.
#[derive(Debug, Clone, Default)]
pub struct LastValue {
    key: String,
    value: Option<Value>,
}

impl LastValue {
    /// New empty channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for LastValue {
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
        match values {
            [] => Ok(false),
            [v] => {
                self.value = Some(v.clone());
                Ok(true)
            }
            _ => Err(GraphError::InvalidUpdate(format!(
                "At key '{}': Can receive only one value per step. Use an Annotated key to handle multiple values.",
                self.key
            ))),
        }
    }
    fn checkpoint(&self) -> Option<Value> {
        self.value.clone()
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        Box::new(LastValue { key: self.key.clone(), value: cp })
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::LastValue
    }
}

/// Like [`LastValue`] but only readable after `finish()` (used by deferred nodes).
#[derive(Debug, Clone, Default)]
pub struct LastValueAfterFinish {
    key: String,
    value: Option<Value>,
    finished: bool,
}

impl LastValueAfterFinish {
    /// New empty channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for LastValueAfterFinish {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        if self.finished { self.value.clone() } else { None }
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        match values.last() {
            None => Ok(false),
            Some(v) => {
                self.finished = false;
                self.value = Some(v.clone());
                Ok(true)
            }
        }
    }
    fn consume(&mut self) -> bool {
        if self.finished {
            self.finished = false;
            self.value = None;
            true
        } else {
            false
        }
    }
    fn finish(&mut self) -> bool {
        if !self.finished && self.value.is_some() {
            self.finished = true;
            true
        } else {
            false
        }
    }
    fn checkpoint(&self) -> Option<Value> {
        self.value.as_ref().map(|v| serde_json::json!([v, self.finished]))
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        let mut c = LastValueAfterFinish { key: self.key.clone(), value: None, finished: false };
        if let Some(Value::Array(a)) = cp {
            if a.len() == 2 {
                c.value = Some(a[0].clone());
                c.finished = a[1].as_bool().unwrap_or(false);
            }
        }
        Box::new(c)
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::LastValueAfterFinish
    }
}
