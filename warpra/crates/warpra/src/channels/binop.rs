use std::sync::Arc;

use serde_json::Value;

use super::{Channel, ChannelKind};
use crate::error::GraphError;
use crate::types::Overwrite;

/// A reducer `(current, update) -> new`.
pub type Reducer = Arc<dyn Fn(Value, Value) -> Result<Value, GraphError> + Send + Sync>;

/// Folds every write into the stored value with a reducer.
#[derive(Clone)]
pub struct BinaryOperatorAggregate {
    key: String,
    reducer: Reducer,
    initial: Option<Value>,
    value: Option<Value>,
    prepare: Option<fn(&mut Value)>,
}

impl BinaryOperatorAggregate {
    /// New channel starting empty (the first write seeds the value without calling the reducer).
    pub fn new(reducer: Reducer) -> Self {
        BinaryOperatorAggregate { key: String::new(), reducer, initial: None, value: None, prepare: None }
    }
    /// New channel from a closure.
    pub fn from_fn<F>(f: F) -> Self
    where
        F: Fn(Value, Value) -> Result<Value, GraphError> + Send + Sync + 'static,
    {
        Self::new(Arc::new(f))
    }
    /// Start from `initial` (plays the role of Python's default-constructed `T()`).
    pub fn with_initial(mut self, initial: Value) -> Self {
        self.value = Some(initial.clone());
        self.initial = Some(initial);
        self
    }
    /// Hook run on each write before persisting/applying it (used for message ids).
    pub fn with_prepare(mut self, f: fn(&mut Value)) -> Self {
        self.prepare = Some(f);
        self
    }
}

impl Channel for BinaryOperatorAggregate {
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
        let mut iter = values.iter();
        if self.value.is_none() {
            // the first write seeds the value (the reducer is not applied to it)
            let first = iter.next().expect("non-empty");
            match Overwrite::detect(first) {
                Some(x) => {
                    self.value = Some(x);
                    // an overwrite as first write: remaining writes after it are ignored
                    return Ok(true);
                }
                None => self.value = Some(first.clone()),
            }
        }
        let mut seen_overwrite = false;
        for v in iter {
            if let Some(x) = Overwrite::detect(v) {
                if seen_overwrite {
                    return Err(GraphError::InvalidUpdate("Can receive only one Overwrite value per super-step.".into()));
                }
                seen_overwrite = true;
                self.value = Some(x);
            } else if !seen_overwrite {
                let cur = self.value.take().unwrap_or(Value::Null);
                self.value = Some((self.reducer)(cur, v.clone())?);
            }
        }
        Ok(true)
    }
    fn checkpoint(&self) -> Option<Value> {
        self.value.clone()
    }
    fn restore(&self, cp: Option<Value>) -> Box<dyn Channel> {
        Box::new(BinaryOperatorAggregate {
            key: self.key.clone(),
            reducer: self.reducer.clone(),
            initial: self.initial.clone(),
            value: cp.or_else(|| self.initial.clone()),
            prepare: self.prepare,
        })
    }
    fn kind(&self) -> ChannelKind {
        ChannelKind::BinaryOperatorAggregate
    }
    fn prepare_write(&self, value: &mut Value) {
        if let Some(f) = self.prepare {
            f(value);
        }
    }
}
