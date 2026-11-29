//! Replay state for subgraph checkpoint loading during time travel.

use std::collections::HashSet;

use parking_lot::Mutex;

use crate::checkpoint::{CheckpointConfig, CheckpointSaver, CheckpointTuple, ListQuery};
use crate::error::GraphError;
use crate::types::consts;

/// Tracks which subgraphs have already loaded their pre-replay checkpoint.
///
/// During a parent replay (time travel to an earlier checkpoint) each subgraph's *first*
/// invocation must restore the checkpoint from before the replay point; later invocations of the
/// same subgraph (for example in a loop) use normal latest-checkpoint loading so they pick up the
/// checkpoints created by the replay itself. One instance is shared by every subgraph run of one
/// parent execution.
#[derive(Debug)]
pub struct ReplayState {
    checkpoint_id: String,
    visited: Mutex<HashSet<String>>,
}

impl ReplayState {
    /// New state replaying from the parent checkpoint `checkpoint_id` (an exclusive upper bound for
    /// subgraph checkpoints).
    pub fn new(checkpoint_id: impl Into<String>) -> Self {
        ReplayState { checkpoint_id: checkpoint_id.into(), visited: Mutex::new(HashSet::new()) }
    }

    /// The parent checkpoint id subgraph checkpoints must precede.
    pub fn checkpoint_id(&self) -> &str {
        &self.checkpoint_id
    }

    /// True the first time a subgraph namespace is seen. Only the last `:task_id` is stripped, so
    /// the same logical subgraph (`"sub_node"`) is recognised across loop iterations even though
    /// each iteration has a different task id, while nested subgraphs stay distinct.
    pub fn is_first_visit(&self, checkpoint_ns: &str) -> bool {
        let stable = match checkpoint_ns.rsplit_once(consts::NS_END) {
            Some((head, _)) => head,
            None => checkpoint_ns,
        };
        self.visited.lock().insert(stable.to_string())
    }

    /// Load the right checkpoint for a subgraph during replay: on the first visit of a namespace the
    /// latest checkpoint created *before* the replay point, afterwards the latest one.
    pub async fn get_checkpoint(&self, checkpoint_ns: &str, saver: &dyn CheckpointSaver, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>, GraphError> {
        let mut at = config.clone();
        at.checkpoint_id = None;
        if self.is_first_visit(checkpoint_ns) {
            let before = CheckpointConfig { thread_id: config.thread_id.clone(), checkpoint_ns: config.checkpoint_ns.clone(), checkpoint_id: Some(self.checkpoint_id.clone()) };
            let mut rows = saver.list(&ListQuery::from(&at), None, Some(&before), Some(1)).await?;
            return Ok(if rows.is_empty() { None } else { Some(rows.remove(0)) });
        }
        Ok(saver.get_tuple(&at).await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_visit_strips_only_the_last_task_id() {
        let r = ReplayState::new("cp");
        assert!(r.is_first_visit("sub:t1"));
        assert!(!r.is_first_visit("sub:t2"), "same logical subgraph in a later iteration");
        assert!(r.is_first_visit("sub:t1|inner:t9"), "a nested subgraph is distinct");
        assert!(!r.is_first_visit("sub:t1|inner:t10"));
        assert!(r.is_first_visit("sub:t3|inner:t11"), "a different parent task keeps its own visit");
        assert!(r.is_first_visit("plain"));
        assert!(!r.is_first_visit("plain"));
        assert_eq!(r.checkpoint_id(), "cp");
    }
}
