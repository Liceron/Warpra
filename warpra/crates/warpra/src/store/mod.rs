//! Long-term memory store: [`BaseStore`] and [`InMemoryStore`] (optional vector index).

mod memory;
mod ops;
mod ttl;

use std::collections::HashMap;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
pub use memory::{IndexConfig, InMemoryStore};
pub use ops::{StoreOp, StoreResult};
pub use ttl::{expiry_after, resolve_put_ttl, resolve_refresh, start_ttl_sweeper, Clock, ManualClock, PutTtl, SystemClock, TTLConfig};
use serde_json::{Map, Value};

use crate::error::GraphError;

/// A stored JSON document addressed by `(namespace, key)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// Hierarchical namespace.
    pub namespace: Vec<String>,
    /// Key within the namespace.
    pub key: String,
    /// The value (a JSON object).
    pub value: Value,
    /// Creation time (the in-memory store resets it on every put).
    pub created_at: DateTime<Utc>,
    /// Last update time.
    pub updated_at: DateTime<Utc>,
}

/// An [`Item`] with a relevance score (set for vector queries).
#[derive(Debug, Clone, PartialEq)]
pub struct SearchItem {
    /// The item.
    pub item: Item,
    /// Cosine similarity for query searches.
    pub score: Option<f64>,
}

/// Search parameters.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Equality / operator filter over the item value.
    pub filter: Option<Map<String, Value>>,
    /// Natural-language query (needs an index).
    pub query: Option<String>,
    /// Page size (default 10).
    pub limit: usize,
    /// Page offset.
    pub offset: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions { filter: None, query: None, limit: 10, offset: 0 }
    }
}

impl SearchOptions {
    /// Set the filter.
    pub fn filter(mut self, f: Value) -> Self {
        self.filter = f.as_object().cloned();
        self
    }
    /// Set the query.
    pub fn query(mut self, q: impl Into<String>) -> Self {
        self.query = Some(q.into());
        self
    }
    /// Set the limit.
    pub fn limit(mut self, n: usize) -> Self {
        self.limit = n;
        self
    }
    /// Set the offset.
    pub fn offset(mut self, n: usize) -> Self {
        self.offset = n;
        self
    }
}

/// Parameters of `list_namespaces`.
#[derive(Debug, Clone)]
pub struct ListNamespacesOptions {
    /// Keep namespaces starting with these labels (`"*"` matches any label).
    pub prefix: Option<Vec<String>>,
    /// Keep namespaces ending with these labels.
    pub suffix: Option<Vec<String>>,
    /// Truncate namespaces to this depth (and dedupe).
    pub max_depth: Option<usize>,
    /// Page size (default 100).
    pub limit: usize,
    /// Page offset.
    pub offset: usize,
}

impl Default for ListNamespacesOptions {
    fn default() -> Self {
        ListNamespacesOptions { prefix: None, suffix: None, max_depth: None, limit: 100, offset: 0 }
    }
}

/// Per-put indexing choice.
#[derive(Debug, Clone, PartialEq)]
pub enum PutIndex {
    /// Do not embed this item.
    Disabled,
    /// Embed these field paths instead of the configured ones.
    Fields(Vec<String>),
}

/// Long-term memory backend (spec 6).
///
/// The five basic operations are required. TTL-aware stores additionally override
/// [`BaseStore::supports_ttl`], [`BaseStore::put_with_ttl`], [`BaseStore::get_with_refresh`],
/// [`BaseStore::search_with_refresh`], [`BaseStore::sweep_ttl`] (and usually make the basic
/// operations call them with the default arguments). [`BaseStore::batch`] has a provided
/// implementation on top of those.
#[async_trait]
pub trait BaseStore: Send + Sync {
    /// Get an item.
    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>, GraphError>;
    /// Insert or replace an item. `value` must be a JSON object.
    async fn put(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>) -> Result<(), GraphError>;
    /// Delete an item (no-op when absent).
    async fn delete(&self, namespace: &[String], key: &str) -> Result<(), GraphError>;
    /// Search items under a namespace prefix.
    async fn search(&self, namespace_prefix: &[String], options: SearchOptions) -> Result<Vec<SearchItem>, GraphError>;
    /// List namespaces.
    async fn list_namespaces(&self, options: ListNamespacesOptions) -> Result<Vec<Vec<String>>, GraphError>;

    /// True when the store honours per-item TTLs.
    fn supports_ttl(&self) -> bool {
        false
    }
    /// The store's TTL configuration, when any.
    fn ttl_config(&self) -> Option<&TTLConfig> {
        None
    }
    /// [`BaseStore::get`] with an explicit refresh choice (`None` = `refresh_on_read`).
    async fn get_with_refresh(&self, namespace: &[String], key: &str, _refresh_ttl: Option<bool>) -> Result<Option<Item>, GraphError> {
        self.get(namespace, key).await
    }
    /// [`BaseStore::search`] with an explicit refresh choice (`None` = `refresh_on_read`).
    async fn search_with_refresh(&self, namespace_prefix: &[String], options: SearchOptions, _refresh_ttl: Option<bool>) -> Result<Vec<SearchItem>, GraphError> {
        self.search(namespace_prefix, options).await
    }
    /// [`BaseStore::put`] with a TTL choice. Stores without TTL support reject [`PutTtl::Minutes`].
    async fn put_with_ttl(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>, ttl: PutTtl) -> Result<(), GraphError> {
        if matches!(ttl, PutTtl::Minutes(_)) && !self.supports_ttl() {
            return Err(GraphError::Store("TTL is not supported by this store. Use a store implementation that supports TTL or set ttl to None.".into()));
        }
        self.put(namespace, key, value, index).await
    }
    /// Delete every expired item now and return how many were removed.
    async fn sweep_ttl(&self) -> Result<usize, GraphError> {
        Ok(0)
    }

    /// Execute operations and return one result per operation, in order.
    ///
    /// Like Python's `batch`: every read (`Get`, `Search`, `ListNamespaces`) sees the state from
    /// before the batch, then the writes are applied with the last write per `(namespace, key)`
    /// winning. All puts are validated before anything is executed. The provided implementation
    /// is not atomic across operations.
    async fn batch(&self, ops: Vec<StoreOp>) -> Result<Vec<StoreResult>, GraphError> {
        for op in &ops {
            if let StoreOp::Put { namespace, value, ttl, .. } = op {
                validate_namespace(namespace)?;
                if !value.is_object() {
                    return Err(GraphError::Store("Value must be a JSON object".into()));
                }
                if matches!(ttl, PutTtl::Minutes(_)) && !self.supports_ttl() {
                    return Err(GraphError::Store("TTL is not supported by this store. Use a store implementation that supports TTL or set ttl to None.".into()));
                }
                resolve_put_ttl(None, *ttl)?;
            }
        }
        let mut last_write: HashMap<(Vec<String>, String), usize> = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            if let StoreOp::Put { namespace, key, .. } | StoreOp::Delete { namespace, key } = op {
                last_write.insert((namespace.clone(), key.clone()), i);
            }
        }
        let mut results = vec![StoreResult::Done; ops.len()];
        for (i, op) in ops.iter().enumerate() {
            match op {
                StoreOp::Get { namespace, key, refresh_ttl } => results[i] = StoreResult::Item(self.get_with_refresh(namespace, key, *refresh_ttl).await?),
                StoreOp::Search { namespace_prefix, options, refresh_ttl } => {
                    results[i] = StoreResult::Items(self.search_with_refresh(namespace_prefix, options.clone(), *refresh_ttl).await?);
                }
                StoreOp::ListNamespaces(o) => results[i] = StoreResult::Namespaces(self.list_namespaces(o.clone()).await?),
                StoreOp::Put { .. } | StoreOp::Delete { .. } => {}
            }
        }
        for (i, op) in ops.into_iter().enumerate() {
            match op {
                StoreOp::Put { namespace, key, value, index, ttl } if last_write.get(&(namespace.clone(), key.clone())) == Some(&i) => {
                    self.put_with_ttl(&namespace, &key, value, index, ttl).await?;
                }
                StoreOp::Delete { namespace, key } if last_write.get(&(namespace.clone(), key.clone())) == Some(&i) => {
                    self.delete(&namespace, &key).await?;
                }
                _ => {}
            }
        }
        Ok(results)
    }
}

/// Validate namespace labels for `put`: non-empty namespace, labels non-empty without `.`,
/// first label not `langgraph`.
pub fn validate_namespace(ns: &[String]) -> Result<(), GraphError> {
    if ns.is_empty() {
        return Err(GraphError::Store("Namespace cannot be empty.".into()));
    }
    for l in ns {
        if l.is_empty() {
            return Err(GraphError::Store(format!("Namespace labels must be non-empty strings. Got: {l:?}")));
        }
        if l.contains('.') {
            return Err(GraphError::Store(format!("Namespace labels cannot contain periods ('.'). Got: {l:?}")));
        }
    }
    if ns[0] == "langgraph" {
        return Err(GraphError::Store("Root label for namespace cannot be \"langgraph\".".into()));
    }
    Ok(())
}
