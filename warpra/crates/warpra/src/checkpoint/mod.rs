//! Checkpoints: data model, the [`CheckpointSaver`] trait, serializer, ids and the in-memory saver.
//!
//! The trait is object-safe and every type in its signatures has public fields so external
//! crates (SQLite / Postgres savers) can implement it.

mod memory;
pub mod msgpack;
mod serde_;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use nexura_core::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use memory::InMemorySaver;
pub use serde_::{JsonSerde, PythonCompatSerde, Serde};

use crate::types::{consts, ChannelVersions, Version};

/// Address of a checkpoint: `(thread_id, checkpoint_ns, checkpoint_id)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CheckpointConfig {
    /// Thread id.
    pub thread_id: String,
    /// Namespace (`""` at the root, `node:task_id|...` for subgraphs).
    pub checkpoint_ns: String,
    /// Checkpoint id (`None` = latest on reads; = parent id on `put`).
    pub checkpoint_id: Option<String>,
}

impl CheckpointConfig {
    /// Config for a thread's root namespace.
    pub fn new(thread_id: impl Into<String>) -> Self {
        CheckpointConfig { thread_id: thread_id.into(), checkpoint_ns: String::new(), checkpoint_id: None }
    }
    /// Set the namespace.
    pub fn with_ns(mut self, ns: impl Into<String>) -> Self {
        self.checkpoint_ns = ns.into();
        self
    }
    /// Set the checkpoint id.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.checkpoint_id = Some(id.into());
        self
    }
}

/// Selection for [`CheckpointSaver::list`]. Unset fields do not restrict.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ListQuery {
    /// Only this thread (`None` = all threads).
    pub thread_id: Option<String>,
    /// Only this namespace (`None` = every namespace).
    pub checkpoint_ns: Option<String>,
    /// Only this checkpoint id.
    pub checkpoint_id: Option<String>,
}

impl ListQuery {
    /// Every namespace of a thread.
    pub fn thread(thread_id: impl Into<String>) -> Self {
        ListQuery { thread_id: Some(thread_id.into()), ..Default::default() }
    }
    /// Restrict to a namespace.
    pub fn with_ns(mut self, ns: impl Into<String>) -> Self {
        self.checkpoint_ns = Some(ns.into());
        self
    }
}

impl From<&CheckpointConfig> for ListQuery {
    fn from(c: &CheckpointConfig) -> Self {
        ListQuery { thread_id: Some(c.thread_id.clone()), checkpoint_ns: Some(c.checkpoint_ns.clone()), checkpoint_id: c.checkpoint_id.clone() }
    }
}

/// A snapshot of all channels (engine format v4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Format version (4).
    pub v: i64,
    /// uuid6 id; lexicographic order == creation order.
    pub id: String,
    /// ISO-8601 UTC timestamp.
    pub ts: String,
    /// Channel snapshots (only channels with a version and a persistable value).
    pub channel_values: BTreeMap<String, Value>,
    /// Version of every channel.
    pub channel_versions: ChannelVersions,
    /// For each node, the channel versions it had consumed when it last ran.
    pub versions_seen: BTreeMap<String, ChannelVersions>,
    /// Channels updated by the step that produced this checkpoint.
    #[serde(default)]
    pub updated_channels: Option<Vec<String>>,
}

impl Checkpoint {
    /// A fresh, empty checkpoint (`id` is a uuid6 with clock_seq -2).
    pub fn empty() -> Self {
        Checkpoint {
            v: 4,
            id: uuid6(-2),
            ts: now_ts(),
            channel_values: BTreeMap::new(),
            channel_versions: BTreeMap::new(),
            versions_seen: BTreeMap::new(),
            updated_channels: None,
        }
    }
}

/// Where a checkpoint came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointSource {
    /// Graph input was applied.
    Input,
    /// A superstep completed.
    Loop,
    /// `update_state`.
    Update,
    /// A fork created by time travel.
    Fork,
}

/// Checkpoint metadata (JSON object).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    /// Origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<CheckpointSource>,
    /// Superstep (`-1` input checkpoint of a fresh thread).
    #[serde(default)]
    pub step: i64,
    /// Ancestor namespace -> checkpoint id.
    #[serde(default)]
    pub parents: BTreeMap<String, String>,
    /// Additional scalar entries copied from run config metadata.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl CheckpointMetadata {
    /// Metadata as a JSON object.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
    /// True when every `filter` entry equals the same top-level metadata key.
    pub fn matches(&self, filter: &Map<String, Value>) -> bool {
        let v = self.to_value();
        filter.iter().all(|(k, fv)| v.get(k).unwrap_or(&Value::Null) == fv)
    }
}

/// `(task_id, channel, value)`.
pub type PendingWrite = (String, String, Value);

/// A stored checkpoint with its config, metadata, parent and pending writes.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointTuple {
    /// Address (with the resolved checkpoint id).
    pub config: CheckpointConfig,
    /// The checkpoint.
    pub checkpoint: Checkpoint,
    /// Its metadata.
    pub metadata: CheckpointMetadata,
    /// Parent checkpoint, when any.
    pub parent_config: Option<CheckpointConfig>,
    /// Writes of the step that follows this checkpoint, in `(task_path, task_id, idx)` order.
    pub pending_writes: Vec<PendingWrite>,
}

/// Persistence backend for checkpoints and pending writes (spec 5.3).
#[async_trait]
pub trait CheckpointSaver: Send + Sync {
    /// Load a checkpoint: exactly `config.checkpoint_id` when set, else the latest of `(thread, ns)`.
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>>;
    /// List checkpoints newest first. `query` restricts thread / namespace / id (an unset namespace
    /// spans every namespace of the thread, an unset thread every thread); `filter` matches
    /// top-level metadata keys; `before` keeps ids strictly smaller; `limit` applies last.
    async fn list(
        &self,
        query: &ListQuery,
        filter: Option<&Map<String, Value>>,
        before: Option<&CheckpointConfig>,
        limit: Option<usize>,
    ) -> Result<Vec<CheckpointTuple>>;
    /// Store a checkpoint. `config.checkpoint_id` is the **parent** id. Returns the new address.
    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig>;
    /// Store writes of a task against `config.checkpoint_id`. Special channels (error / interrupt /
    /// resume) are upserted at fixed indexes; regular writes are insert-or-ignore.
    async fn put_writes(&self, config: &CheckpointConfig, writes: &[(String, Value)], task_id: &str, task_path: &str) -> Result<()>;
    /// Delete every checkpoint and write of a thread (all namespaces).
    async fn delete_thread(&self, thread_id: &str) -> Result<()>;
    /// Delete every checkpoint (all threads, all namespaces) whose metadata `run_id` is in
    /// `run_ids`, together with the writes of those checkpoints. A surviving checkpoint whose
    /// parent was deleted is left without a parent. Empty input and unknown ids are no-ops.
    ///
    /// The default implementation returns an "unsupported" error (for third-party savers).
    async fn delete_for_runs(&self, _run_ids: &[String]) -> Result<()> {
        Err(unsupported("delete_for_runs"))
    }
    /// Copy every checkpoint, write and channel blob of `source_thread_id` (all namespaces) to
    /// `target_thread_id`, keeping checkpoint ids, parent links, metadata and ordering. The
    /// source is untouched; a missing source copies nothing; copying a thread onto itself is a
    /// no-op. Rows already present on the target are overwritten (checkpoints) or kept (writes).
    ///
    /// The default implementation returns an "unsupported" error (for third-party savers).
    async fn copy_thread(&self, _source_thread_id: &str, _target_thread_id: &str) -> Result<()> {
        Err(unsupported("copy_thread"))
    }
    /// Prune the given threads: [`PruneStrategy::KeepLatest`] keeps only the newest checkpoint of
    /// each namespace (with its writes and the blobs it references; a kept checkpoint whose parent
    /// is deleted loses its parent link; a subgraph *call* namespace is dropped together with the
    /// root checkpoint it started from), [`PruneStrategy::Delete`] removes everything. Empty
    /// input and unknown threads are no-ops.
    ///
    /// The default implementation returns an "unsupported" error (for third-party savers).
    async fn prune(&self, _thread_ids: &[String], _strategy: PruneStrategy) -> Result<()> {
        Err(unsupported("prune"))
    }
    /// Next channel version.
    fn get_next_version(&self, current: Option<&Version>) -> Version {
        Version::next(current)
    }
}

/// Strategy of [`CheckpointSaver::prune`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PruneStrategy {
    /// Keep only the latest checkpoint of each namespace (Python `"keep_latest"`).
    #[default]
    KeepLatest,
    /// Remove every checkpoint, write and blob of the thread (Python `"delete"`).
    Delete,
}

impl PruneStrategy {
    /// The Python name: `"keep_latest"` or `"delete"`.
    pub fn as_str(self) -> &'static str {
        match self {
            PruneStrategy::KeepLatest => "keep_latest",
            PruneStrategy::Delete => "delete",
        }
    }
}

impl std::str::FromStr for PruneStrategy {
    type Err = nexura_core::NexuraError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "keep_latest" => Ok(PruneStrategy::KeepLatest),
            "delete" => Ok(PruneStrategy::Delete),
            other => Err(nexura_core::NexuraError::Validation(format!("Unknown prune strategy: {other:?}"))),
        }
    }
}

fn unsupported(op: &str) -> nexura_core::NexuraError {
    nexura_core::NexuraError::Capability { provider: "checkpoint saver".into(), capability: op.into() }
}

/// The newest checkpoint of one namespace, as input of [`dropped_subgraph_call_namespaces`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PruneHead {
    /// Namespace.
    pub ns: String,
    /// Id of its latest checkpoint.
    pub head_id: String,
    /// Root-graph checkpoint the namespace's latest checkpoint started from (`metadata.parents[""]`).
    pub root_id: Option<String>,
}

/// Namespaces `keep_latest` drops entirely: subgraph *call* namespaces (they contain `:`) whose
/// root checkpoint is stored but is not the root namespace's kept (latest) checkpoint. A
/// `checkpointer=True` subgraph namespace (no `:`) keeps its latest checkpoint, and a call whose
/// root checkpoint is not saved (yet) is kept. `saved_roots` lists the root-namespace checkpoint
/// ids that exist.
pub fn dropped_subgraph_call_namespaces(heads: &[PruneHead], saved_roots: &std::collections::BTreeSet<String>) -> std::collections::BTreeSet<String> {
    let kept_root = heads.iter().find(|h| h.ns.is_empty()).map(|h| h.head_id.as_str());
    heads
        .iter()
        .filter(|h| h.ns.contains(':'))
        .filter(|h| h.root_id.as_deref().is_some_and(|r| saved_roots.contains(r) && Some(r) != kept_root))
        .map(|h| h.ns.clone())
        .collect()
}

/// Metadata `run_id` (a string entry), as used by `delete_for_runs`.
pub fn metadata_run_id(m: &CheckpointMetadata) -> Option<&str> {
    m.extra.get("run_id").and_then(Value::as_str)
}

/// Row index of a write: fixed negative for special channels, positional otherwise.
pub fn write_idx(channel: &str, position: usize) -> i64 {
    consts::writes_idx(channel).unwrap_or(position as i64)
}

/// Sort key of pending writes `(task_path, task_id, idx)`.
pub fn writes_sort_key(task_path: &str, task_id: &str, idx: i64) -> (String, String, i64) {
    (task_path.to_string(), task_id.to_string(), idx)
}

/// True when every channel in `writes` is a special (fixed-index) channel.
pub fn all_special(writes: &[(String, Value)]) -> bool {
    !writes.is_empty() && writes.iter().all(|(c, _)| consts::writes_idx(c).is_some())
}

/// Metadata filter key validation (`^[a-zA-Z0-9_.-]+$`) for SQL-backed savers.
pub fn is_valid_filter_key(k: &str) -> bool {
    !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Current time as `2024-05-04T06:32:42.235444+00:00`.
pub fn now_ts() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, false)
}

static LAST_UUID6_TS: AtomicU64 = AtomicU64::new(0);

/// Generate a uuid6 string whose lexicographic order follows creation order within the process.
/// `clock_seq` (masked to 14 bits) carries the superstep.
pub fn uuid6(clock_seq: i64) -> String {
    let now_ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    let want = now_ns / 100 + 0x01B2_1DD2_1381_4000;
    let mut cur = LAST_UUID6_TS.load(Ordering::SeqCst);
    let t = loop {
        let cand = want.max(cur + 1);
        match LAST_UUID6_TS.compare_exchange(cur, cand, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => break cand,
            Err(actual) => cur = actual,
        }
    };
    let time_high_mid = ((t >> 12) & 0xFFFF_FFFF_FFFF) as u128;
    let time_low = (t & 0xFFF) as u128;
    let clock = (clock_seq & 0x3FFF) as u128;
    let node = (rand::random::<u64>() & 0xFFFF_FFFF_FFFF) as u128;
    let n: u128 = (time_high_mid << 80) | (6u128 << 76) | (time_low << 64) | (0b10u128 << 62) | (clock << 48) | node;
    uuid::Uuid::from_u128(n).to_string()
}

/// The 16 raw bytes of a checkpoint id (falls back to the UTF-8 bytes, hashed down, for non-uuid ids).
pub fn checkpoint_id_bytes(id: &str) -> Vec<u8> {
    match uuid::Uuid::parse_str(id) {
        Ok(u) => u.as_bytes().to_vec(),
        Err(_) => id.as_bytes().to_vec(),
    }
}

/// Copy only scalar (str / number / bool) entries of run metadata, never overwriting existing keys.
pub fn scalar_metadata(src: &Map<String, Value>, extra: &mut Map<String, Value>) {
    const EXCLUDED: [&str; 9] = [
        "thread_id",
        "checkpoint_id",
        "checkpoint_ns",
        "checkpoint_map",
        "langgraph_step",
        "langgraph_node",
        "langgraph_triggers",
        "langgraph_path",
        "langgraph_checkpoint_ns",
    ];
    for (k, v) in src {
        if k.starts_with("__") || EXCLUDED.contains(&k.as_str()) || extra.contains_key(k) {
            continue;
        }
        match v {
            Value::String(s) => {
                extra.insert(k.clone(), Value::String(s.replace('\0', "")));
            }
            Value::Number(_) | Value::Bool(_) => {
                extra.insert(k.clone(), v.clone());
            }
            _ => {}
        }
    }
}

/// Build the next checkpoint from the previous one and the live channels (`create_checkpoint`).
pub fn create_checkpoint(
    prev: &Checkpoint,
    channels: &std::collections::BTreeMap<String, Value>,
    step: i64,
    updated: Option<&std::collections::BTreeSet<String>>,
) -> Checkpoint {
    Checkpoint {
        v: 4,
        id: uuid6(step),
        ts: now_ts(),
        channel_values: channels.clone(),
        channel_versions: prev.channel_versions.clone(),
        versions_seen: prev.versions_seen.clone(),
        updated_channels: updated.map(|u| u.iter().cloned().collect()),
    }
}

#[cfg(test)]
mod prune_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn head(ns: &str, id: &str, root: Option<&str>) -> PruneHead {
        PruneHead { ns: ns.into(), head_id: id.into(), root_id: root.map(str::to_string) }
    }

    #[test]
    fn subgraph_call_namespaces_follow_their_root_checkpoint() {
        let heads = vec![
            head("", "r3", None),
            head("a:1", "x", Some("r1")),      // root saved, not the kept one -> dropped
            head("b:2", "y", Some("r3")),      // root is the kept checkpoint -> kept
            head("c:3", "z", Some("missing")), // root not saved yet -> kept
            head("persist", "p", Some("r1")),  // no task id: checkpointer=True style -> kept
            head("d:4", "w", None),            // no recorded root -> kept
        ];
        let saved: BTreeSet<String> = ["r1", "r3"].iter().map(|s| s.to_string()).collect();
        let dropped = dropped_subgraph_call_namespaces(&heads, &saved);
        assert_eq!(dropped.into_iter().collect::<Vec<_>>(), vec!["a:1".to_string()]);
    }

    #[test]
    fn run_id_helper_and_defaults() {
        let mut m = CheckpointMetadata::default();
        assert_eq!(metadata_run_id(&m), None);
        m.extra.insert("run_id".into(), Value::from("r"));
        assert_eq!(metadata_run_id(&m), Some("r"));
        m.extra.insert("run_id".into(), Value::from(5));
        assert_eq!(metadata_run_id(&m), None, "only string run ids match");
    }

    #[tokio::test]
    async fn third_party_savers_get_a_clear_unsupported_error() {
        struct Minimal;
        #[async_trait]
        impl CheckpointSaver for Minimal {
            async fn get_tuple(&self, _: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
                Ok(None)
            }
            async fn list(&self, _: &ListQuery, _: Option<&Map<String, Value>>, _: Option<&CheckpointConfig>, _: Option<usize>) -> Result<Vec<CheckpointTuple>> {
                Ok(vec![])
            }
            async fn put(&self, c: &CheckpointConfig, _: &Checkpoint, _: &CheckpointMetadata, _: &ChannelVersions) -> Result<CheckpointConfig> {
                Ok(c.clone())
            }
            async fn put_writes(&self, _: &CheckpointConfig, _: &[(String, Value)], _: &str, _: &str) -> Result<()> {
                Ok(())
            }
            async fn delete_thread(&self, _: &str) -> Result<()> {
                Ok(())
            }
        }
        let s = Minimal;
        for e in [s.delete_for_runs(&[]).await.unwrap_err(), s.copy_thread("a", "b").await.unwrap_err(), s.prune(&[], PruneStrategy::Delete).await.unwrap_err()] {
            assert!(e.to_string().contains("does not support"), "{e}");
        }
    }
}
