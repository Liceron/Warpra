//! Batched store operations ([`StoreOp`] / [`StoreResult`]).

use serde_json::Value;

use super::{Item, ListNamespacesOptions, PutIndex, PutTtl, SearchItem, SearchOptions};

/// One operation of [`BaseStore::batch`](super::BaseStore::batch).
#[derive(Debug, Clone)]
pub enum StoreOp {
    /// Get an item. `refresh_ttl = None` uses the store's `refresh_on_read`.
    Get {
        /// Namespace.
        namespace: Vec<String>,
        /// Key.
        key: String,
        /// Refresh the item's TTL.
        refresh_ttl: Option<bool>,
    },
    /// Insert or replace an item.
    Put {
        /// Namespace.
        namespace: Vec<String>,
        /// Key.
        key: String,
        /// The value (a JSON object).
        value: Value,
        /// Indexing choice.
        index: Option<PutIndex>,
        /// TTL choice.
        ttl: PutTtl,
    },
    /// Delete an item.
    Delete {
        /// Namespace.
        namespace: Vec<String>,
        /// Key.
        key: String,
    },
    /// Search under a namespace prefix.
    Search {
        /// Namespace prefix.
        namespace_prefix: Vec<String>,
        /// Search parameters.
        options: SearchOptions,
        /// Refresh the TTL of returned items.
        refresh_ttl: Option<bool>,
    },
    /// List namespaces.
    ListNamespaces(ListNamespacesOptions),
}

impl StoreOp {
    /// Get with the store's default refresh behaviour.
    pub fn get(namespace: &[String], key: &str) -> Self {
        StoreOp::Get { namespace: namespace.to_vec(), key: key.to_string(), refresh_ttl: None }
    }
    /// Put with default index and TTL.
    pub fn put(namespace: &[String], key: &str, value: Value) -> Self {
        StoreOp::Put { namespace: namespace.to_vec(), key: key.to_string(), value, index: None, ttl: PutTtl::Default }
    }
    /// Put with an explicit TTL.
    pub fn put_ttl(namespace: &[String], key: &str, value: Value, ttl: PutTtl) -> Self {
        StoreOp::Put { namespace: namespace.to_vec(), key: key.to_string(), value, index: None, ttl }
    }
    /// Delete.
    pub fn delete(namespace: &[String], key: &str) -> Self {
        StoreOp::Delete { namespace: namespace.to_vec(), key: key.to_string() }
    }
    /// Search with the store's default refresh behaviour.
    pub fn search(namespace_prefix: &[String], options: SearchOptions) -> Self {
        StoreOp::Search { namespace_prefix: namespace_prefix.to_vec(), options, refresh_ttl: None }
    }
    /// List namespaces.
    pub fn list_namespaces(options: ListNamespacesOptions) -> Self {
        StoreOp::ListNamespaces(options)
    }
}

/// Result of one [`StoreOp`], at the same position.
#[derive(Debug, Clone, PartialEq)]
pub enum StoreResult {
    /// Result of `Get`.
    Item(Option<Item>),
    /// Result of `Search`.
    Items(Vec<SearchItem>),
    /// Result of `ListNamespaces`.
    Namespaces(Vec<Vec<String>>),
    /// Result of `Put` / `Delete`.
    Done,
}
