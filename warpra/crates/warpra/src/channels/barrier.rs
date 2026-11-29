use std::collections::BTreeSet;

use serde_json::Value;

use super::{Channel, ChannelKind};
use crate::error::GraphError;

/// Fires once every named writer has written, then resets (join barrier).
#[derive(Debug, Clone)]
pub struct NamedBarrierValue {
    key: String,
    names: BTreeSet<String>,
    seen: BTreeSet<String>,
    after_finish: bool,
    finished: bool,
}

impl NamedBarrierValue {
    /// Barrier over `names`.
    pub fn new<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        NamedBarrierValue {
            key: String::new(),
            names: names.into_iter().map(Into::into).collect(),
            seen: BTreeSet::new(),
            after_finish: false,
            finished: false,
        }
    }
    /// Barrier that additionally needs `finish()` (deferred nodes).
    pub fn after_finish<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut b = Self::new(names);
        b.after_finish = true;
        b
    }
    fn complete(&self) -> bool {
        self.seen == self.names && (!self.after_finish || self.finished)
    }
}

impl Channel for NamedBarrierValue {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: String) {
        self.key = key;
    }
    fn get(&self) -> Option<Value> {
        if self.complete() { Some(Value::Null) } else { None }
    }
    fn update(&mut self, values: &[Value]) -> Result<bool, GraphError> {
        let mut updated = false;
        for v in values {
            let name = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            if !self.names.contains(&name) {
                return Err(GraphError::InvalidUpdate(format!("At key '{}': Value {} not in {:?}", self.key, name, self.names)));
            }
            if self.seen.insert(name) {
                updated = true;
            }
        }
        Ok(updated)
    }
    fn consume(&mut self) -> bool {
        if self.complete() {
            self.seen.clear();
            self.finished = false;
            true
        } else {
            false
        }
    }
    fn finish(&mut self) -> bool {
        if self.after_finish && !self.finished && self.seen == self.names {
            self.finished = true;
            true
        } else {
            false
        }
    }
    fn checkpoint(&self) -> Option<Value> {
        let seen: Vec<Value> = self.seen.iter().cloned().map(Value::String).collect();
        if self.after_finish {
            Some(serde_json::json!([seen, self.finished]))
        } else {
            Some(Value::Array(seen))
        }
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        let mut c = NamedBarrierValue { key: self.key.clone(), names: self.names.clone(), seen: BTreeSet::new(), after_finish: self.after_finish, finished: false };
        let strs = |v: &Value| -> BTreeSet<String> { v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default() };
        if let Some(Value::Array(a)) = cp {
            if self.after_finish && a.len() == 2 && a[0].is_array() {
                c.seen = strs(&a[0]);
                c.finished = a[1].as_bool().unwrap_or(false);
            } else {
                c.seen = strs(&Value::Array(a));
            }
        }
        Box::new(c)
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::NamedBarrier
    }
}
