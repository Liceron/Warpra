use std::collections::{BTreeMap, BTreeSet, HashMap};

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use parking_lot::Mutex;
use serde_json::{Map, Value};

use super::{
    all_special, dropped_subgraph_call_namespaces, metadata_run_id, write_idx, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, CheckpointTuple, JsonSerde,
    ListQuery, PendingWrite, PruneHead, PruneStrategy, Serde,
};
use crate::types::ChannelVersions;

type Typed = (String, Vec<u8>);
type WritesKey = (String, String, String);

#[derive(Clone)]
struct StoredCheckpoint {
    checkpoint: Typed,
    metadata: Typed,
    parent: Option<String>,
}

#[derive(Clone)]
struct StoredWrite {
    task_id: String,
    channel: String,
    value: Typed,
    task_path: String,
}

#[derive(Default)]
struct Inner {
    // (thread, ns) -> checkpoint_id -> stored
    storage: HashMap<(String, String), BTreeMap<String, StoredCheckpoint>>,
    // (thread, ns, checkpoint_id) -> (task_id, idx) -> write
    writes: HashMap<WritesKey, BTreeMap<(String, i64), StoredWrite>>,
}

/// In-memory [`CheckpointSaver`]. Values are round-tripped through the serializer so callers
/// never share state with the saver.
pub struct InMemorySaver {
    inner: Mutex<Inner>,
    serde: Box<dyn Serde>,
}

impl Default for InMemorySaver {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemorySaver {
    /// New saver using the JSON serializer.
    pub fn new() -> Self {
        InMemorySaver { inner: Mutex::new(Inner::default()), serde: Box::new(JsonSerde) }
    }
    /// New saver with a custom serializer.
    pub fn with_serde(serde: Box<dyn Serde>) -> Self {
        InMemorySaver { inner: Mutex::new(Inner::default()), serde }
    }

    fn dump<T: serde::Serialize>(&self, v: &T) -> Result<Typed> {
        let v = serde_json::to_value(v).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        self.serde.dumps_typed(&v)
    }
    fn load<T: serde::de::DeserializeOwned>(&self, t: &Typed) -> Result<T> {
        let v = self.serde.loads_typed(&t.0, &t.1)?;
        serde_json::from_value(v).map_err(|e| NexuraError::Serialization(e.to_string()))
    }

    fn build_tuple(&self, inner: &Inner, thread: &str, ns: &str, id: &str, stored: &StoredCheckpoint) -> Result<CheckpointTuple> {
        let checkpoint: Checkpoint = self.load(&stored.checkpoint)?;
        let metadata: CheckpointMetadata = self.load(&stored.metadata)?;
        let mut pw: Vec<(String, String, i64, PendingWrite)> = Vec::new();
        if let Some(ws) = inner.writes.get(&(thread.to_string(), ns.to_string(), id.to_string())) {
            for ((task_id, idx), w) in ws {
                let value = self.serde.loads_typed(&w.value.0, &w.value.1)?;
                pw.push((w.task_path.clone(), task_id.clone(), *idx, (w.task_id.clone(), w.channel.clone(), value)));
            }
        }
        pw.sort_by(|a, b| (&a.0, &a.1, a.2).cmp(&(&b.0, &b.1, b.2)));
        Ok(CheckpointTuple {
            config: CheckpointConfig { thread_id: thread.into(), checkpoint_ns: ns.into(), checkpoint_id: Some(id.into()) },
            checkpoint,
            metadata,
            parent_config: stored
                .parent
                .as_ref()
                .map(|p| CheckpointConfig { thread_id: thread.into(), checkpoint_ns: ns.into(), checkpoint_id: Some(p.clone()) }),
            pending_writes: pw.into_iter().map(|x| x.3).collect(),
        })
    }
}

#[async_trait]
impl CheckpointSaver for InMemorySaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let inner = self.inner.lock();
        let Some(map) = inner.storage.get(&(config.thread_id.clone(), config.checkpoint_ns.clone())) else {
            return Ok(None);
        };
        let entry = match &config.checkpoint_id {
            Some(id) => map.get_key_value(id),
            None => map.iter().next_back(),
        };
        match entry {
            None => Ok(None),
            Some((id, stored)) => Ok(Some(self.build_tuple(&inner, &config.thread_id, &config.checkpoint_ns, id, stored)?)),
        }
    }

    async fn list(
        &self,
        query: &ListQuery,
        filter: Option<&Map<String, Value>>,
        before: Option<&CheckpointConfig>,
        limit: Option<usize>,
    ) -> Result<Vec<CheckpointTuple>> {
        let inner = self.inner.lock();
        let mut keys: Vec<&(String, String)> = inner
            .storage
            .keys()
            .filter(|(t, ns)| query.thread_id.as_ref().is_none_or(|q| q == t) && query.checkpoint_ns.as_ref().is_none_or(|q| q == ns))
            .collect();
        keys.sort();
        let before_id = before.and_then(|b| b.checkpoint_id.clone());
        let mut out: Vec<CheckpointTuple> = Vec::new();
        for (t, ns) in keys {
            for (id, stored) in inner.storage[&(t.clone(), ns.clone())].iter() {
                if let Some(cid) = &query.checkpoint_id {
                    if cid != id {
                        continue;
                    }
                }
                if let Some(b) = &before_id {
                    if id >= b {
                        continue;
                    }
                }
                let tup = self.build_tuple(&inner, t, ns, id, stored)?;
                if let Some(f) = filter {
                    if !tup.metadata.matches(f) {
                        continue;
                    }
                }
                out.push(tup);
            }
        }
        out.sort_by(|a, b| b.config.checkpoint_id.cmp(&a.config.checkpoint_id));
        if let Some(l) = limit {
            out.truncate(l);
        }
        Ok(out)
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        _new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let stored = StoredCheckpoint { checkpoint: self.dump(checkpoint)?, metadata: self.dump(metadata)?, parent: config.checkpoint_id.clone() };
        self.inner
            .lock()
            .storage
            .entry((config.thread_id.clone(), config.checkpoint_ns.clone()))
            .or_default()
            .insert(checkpoint.id.clone(), stored);
        Ok(CheckpointConfig { thread_id: config.thread_id.clone(), checkpoint_ns: config.checkpoint_ns.clone(), checkpoint_id: Some(checkpoint.id.clone()) })
    }

    async fn put_writes(&self, config: &CheckpointConfig, writes: &[(String, Value)], task_id: &str, task_path: &str) -> Result<()> {
        let id = config.checkpoint_id.clone().ok_or_else(|| NexuraError::Storage("put_writes requires config.checkpoint_id".into()))?;
        let special = all_special(writes);
        let mut dumped = Vec::with_capacity(writes.len());
        for (i, (c, v)) in writes.iter().enumerate() {
            dumped.push((write_idx(c, i), c.clone(), self.serde.dumps_typed(v)?));
        }
        let mut inner = self.inner.lock();
        let map = inner.writes.entry((config.thread_id.clone(), config.checkpoint_ns.clone(), id)).or_default();
        for (idx, channel, value) in dumped {
            let key = (task_id.to_string(), idx);
            if !special && map.contains_key(&key) {
                continue; // insert-or-ignore
            }
            map.insert(key, StoredWrite { task_id: task_id.to_string(), channel, value, task_path: task_path.to_string() });
        }
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let mut inner = self.inner.lock();
        inner.storage.retain(|(t, _), _| t != thread_id);
        inner.writes.retain(|(t, _, _), _| t != thread_id);
        Ok(())
    }

    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let wanted: BTreeSet<&str> = run_ids.iter().map(String::as_str).collect();
        let mut inner = self.inner.lock();
        let mut doomed: Vec<(String, String, String)> = Vec::new();
        for ((thread, ns), map) in &inner.storage {
            for (id, stored) in map {
                let meta: CheckpointMetadata = self.load(&stored.metadata)?;
                if metadata_run_id(&meta).is_some_and(|r| wanted.contains(r)) {
                    doomed.push((thread.clone(), ns.clone(), id.clone()));
                }
            }
        }
        for (thread, ns, id) in &doomed {
            inner.writes.remove(&(thread.clone(), ns.clone(), id.clone()));
            if let Some(map) = inner.storage.get_mut(&(thread.clone(), ns.clone())) {
                map.remove(id);
            }
        }
        for (thread, ns, id) in &doomed {
            if let Some(map) = inner.storage.get_mut(&(thread.clone(), ns.clone())) {
                for stored in map.values_mut() {
                    if stored.parent.as_deref() == Some(id.as_str()) {
                        stored.parent = None;
                    }
                }
            }
        }
        inner.storage.retain(|_, m| !m.is_empty());
        Ok(())
    }

    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        if source_thread_id == target_thread_id {
            return Ok(());
        }
        let mut inner = self.inner.lock();
        let cps: Vec<((String, String), BTreeMap<String, StoredCheckpoint>)> =
            inner.storage.iter().filter(|((t, _), _)| t == source_thread_id).map(|(k, v)| (k.clone(), v.clone())).collect();
        let ws: Vec<(WritesKey, BTreeMap<(String, i64), StoredWrite>)> =
            inner.writes.iter().filter(|((t, _, _), _)| t == source_thread_id).map(|(k, v)| (k.clone(), v.clone())).collect();
        for ((_, ns), map) in cps {
            inner.storage.entry((target_thread_id.to_string(), ns)).or_default().extend(map);
        }
        for ((_, ns, id), map) in ws {
            let target = inner.writes.entry((target_thread_id.to_string(), ns, id)).or_default();
            for (k, w) in map {
                target.entry(k).or_insert(w); // insert-or-ignore, like put_writes
            }
        }
        Ok(())
    }

    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if strategy == PruneStrategy::Delete {
            for t in thread_ids {
                self.delete_thread(t).await?;
            }
            return Ok(());
        }
        let mut inner = self.inner.lock();
        for thread in thread_ids {
            let namespaces: Vec<String> = inner.storage.keys().filter(|(t, _)| t == thread).map(|(_, ns)| ns.clone()).collect();
            let mut heads: Vec<PruneHead> = Vec::new();
            for ns in &namespaces {
                let map = &inner.storage[&(thread.clone(), ns.clone())];
                let Some((head_id, stored)) = map.iter().next_back() else { continue };
                let meta: CheckpointMetadata = self.load(&stored.metadata)?;
                heads.push(PruneHead { ns: ns.clone(), head_id: head_id.clone(), root_id: meta.parents.get("").cloned() });
            }
            let saved_roots: BTreeSet<String> = inner.storage.get(&(thread.clone(), String::new())).map(|m| m.keys().cloned().collect()).unwrap_or_default();
            let dropped = dropped_subgraph_call_namespaces(&heads, &saved_roots);
            for h in &heads {
                let key = (thread.clone(), h.ns.clone());
                if dropped.contains(&h.ns) {
                    inner.storage.remove(&key);
                    inner.writes.retain(|(t, ns, _), _| !(t == thread && *ns == h.ns));
                    continue;
                }
                if let Some(map) = inner.storage.get_mut(&key) {
                    map.retain(|id, _| *id == h.head_id);
                    if let Some(head) = map.get_mut(&h.head_id) {
                        head.parent = None;
                    }
                }
                inner.writes.retain(|(t, ns, id), _| !(t == thread && *ns == h.ns && *id != h.head_id));
            }
        }
        Ok(())
    }
}
