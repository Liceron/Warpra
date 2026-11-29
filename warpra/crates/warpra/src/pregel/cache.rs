//! Node result cache.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;

/// Cached writes of a node.
pub type CachedWrites = Vec<(String, Value)>;
type CacheEntryKey = (Vec<String>, String);

/// Cache backend for [`crate::types::CachePolicy`].
#[async_trait]
pub trait Cache: Send + Sync {
    /// Look up a value.
    async fn get(&self, ns: &[String], key: &str) -> Option<CachedWrites>;
    /// Store a value with an optional ttl in seconds.
    async fn set(&self, ns: &[String], key: &str, value: CachedWrites, ttl: Option<u64>);
    /// Clear the given namespace (all when `None`).
    async fn clear(&self, ns: Option<&[String]>);
}

/// In-memory cache with lazy ttl expiry.
#[derive(Default)]
pub struct InMemoryCache {
    inner: Mutex<HashMap<CacheEntryKey, (CachedWrites, Option<Instant>)>>,
}

impl InMemoryCache {
    /// New empty cache.
    pub fn new() -> Self {
        Self::default()
    }
    /// Number of live entries.
    pub fn len(&self) -> usize {
        let now = Instant::now();
        self.inner.lock().values().filter(|(_, exp)| exp.is_none_or(|e| e > now)).count()
    }
    /// True when no live entries exist.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl Cache for InMemoryCache {
    async fn get(&self, ns: &[String], key: &str) -> Option<CachedWrites> {
        let mut g = self.inner.lock();
        let k = (ns.to_vec(), key.to_string());
        match g.get(&k) {
            Some((v, exp)) => {
                if exp.is_some_and(|e| e <= Instant::now()) {
                    g.remove(&k);
                    None
                } else {
                    Some(v.clone())
                }
            }
            None => None,
        }
    }
    async fn set(&self, ns: &[String], key: &str, value: CachedWrites, ttl: Option<u64>) {
        let exp = ttl.map(|s| Instant::now() + Duration::from_secs(s));
        self.inner.lock().insert((ns.to_vec(), key.to_string()), (value, exp));
    }
    async fn clear(&self, ns: Option<&[String]>) {
        let mut g = self.inner.lock();
        match ns {
            None => g.clear(),
            Some(n) => g.retain(|(kns, _), _| !kns.starts_with(n)),
        }
    }
}
