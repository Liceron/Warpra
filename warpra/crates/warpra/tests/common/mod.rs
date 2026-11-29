#![allow(dead_code)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use warpra::{node_fn, InMemorySaver, Node, NodeCtx, NodeError, RunConfig};
use serde_json::Value;

/// A node that always returns the same update.
pub fn constant(v: Value) -> impl Node + 'static {
    node_fn(move |_i: Value, _c: NodeCtx| {
        let v = v.clone();
        async move { Ok::<Value, NodeError>(v) }
    })
}

/// A node that counts its executions and returns a fixed update.
pub fn counting(counter: Arc<AtomicUsize>, v: Value) -> impl Node + 'static {
    node_fn(move |_i: Value, _c: NodeCtx| {
        counter.fetch_add(1, Ordering::SeqCst);
        let v = v.clone();
        async move { Ok::<Value, NodeError>(v) }
    })
}

pub fn saver() -> Arc<InMemorySaver> {
    Arc::new(InMemorySaver::new())
}

pub fn cfg(thread: &str) -> RunConfig {
    RunConfig::thread(thread)
}

pub fn counter() -> Arc<AtomicUsize> {
    Arc::new(AtomicUsize::new(0))
}

pub fn count(c: &Arc<AtomicUsize>) -> usize {
    c.load(Ordering::SeqCst)
}
