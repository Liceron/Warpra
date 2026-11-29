use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use indexmap::IndexMap;
use nexura_core::{EmbedPurpose, EmbeddingModel, ExecutionContext};
use parking_lot::Mutex;
use serde_json::{Map, Value};
use tokio::task::JoinHandle;

use super::{
    expiry_after, resolve_put_ttl, resolve_refresh, start_ttl_sweeper, validate_namespace, BaseStore, Clock, Item, ListNamespacesOptions, PutIndex, PutTtl, SearchItem,
    SearchOptions, SystemClock, TTLConfig,
};
use crate::error::GraphError;

/// Vector index configuration for [`InMemoryStore`].
#[derive(Clone)]
pub struct IndexConfig {
    /// Embedding model used for documents and queries.
    pub embedder: Arc<dyn EmbeddingModel>,
    /// Field paths to embed (`"$"` = the whole object). Supported: `a.b`, `[0]`, `[-1]`, `[*]`, `*`.
    pub fields: Vec<String>,
}

impl IndexConfig {
    /// Index the whole value (`"$"`).
    pub fn new(embedder: Arc<dyn EmbeddingModel>) -> Self {
        IndexConfig { embedder, fields: vec!["$".into()] }
    }
    /// Index specific field paths.
    pub fn with_fields<I, S>(mut self, fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.fields = fields.into_iter().map(Into::into).collect();
        self
    }
}

type Ns = Vec<String>;
type Vectors = Vec<(String, Vec<f32>)>;

struct Entry {
    item: Item,
    ttl_minutes: Option<f64>,
    expires_at: Option<DateTime<Utc>>,
}

impl Entry {
    fn expired(&self, now: DateTime<Utc>) -> bool {
        self.expires_at.is_some_and(|e| e <= now)
    }
}

#[derive(Default)]
struct Data {
    items: IndexMap<Ns, IndexMap<String, Entry>>,
    vectors: HashMap<(Ns, String), Vectors>,
}

/// In-memory [`BaseStore`] with an optional cosine-similarity vector index and TTL support.
pub struct InMemoryStore {
    data: Mutex<Data>,
    index: Option<IndexConfig>,
    ttl: Option<TTLConfig>,
    clock: Arc<dyn Clock>,
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryStore {
    /// Store without a vector index (queries are ignored).
    pub fn new() -> Self {
        InMemoryStore { data: Mutex::new(Data::default()), index: None, ttl: None, clock: Arc::new(SystemClock) }
    }
    /// Store with a vector index.
    pub fn with_index(index: IndexConfig) -> Self {
        InMemoryStore { index: Some(index), ..Self::new() }
    }
    /// Set the TTL configuration (default TTL, refresh-on-read, expired-item visibility).
    pub fn with_ttl(mut self, ttl: TTLConfig) -> Self {
        self.ttl = Some(ttl);
        self
    }
    /// Use a custom clock (e.g. [`ManualClock`](super::ManualClock) in tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
    /// Spawn the background TTL sweeper (see [`start_ttl_sweeper`]).
    pub fn start_ttl_sweeper(self: &Arc<Self>, interval: Duration) -> JoinHandle<()> {
        start_ttl_sweeper(self, interval)
    }
    fn omit_expired(&self) -> bool {
        self.ttl.as_ref().is_none_or(|c| c.omit_expired)
    }
    fn live(&self, e: &Entry, now: DateTime<Utc>) -> bool {
        !self.omit_expired() || !e.expired(now)
    }
}

fn tokenize(path: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_br = false;
    for ch in path.chars() {
        match ch {
            '[' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                in_br = true;
                cur.push('[');
            }
            ']' => {
                cur.push(']');
                out.push(std::mem::take(&mut cur));
                in_br = false;
            }
            '.' if !in_br => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn sorted_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys.iter().map(|k| format!("{}:{}", serde_json::to_string(k).unwrap_or_default(), sorted_json(&m[*k]))).collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(sorted_json).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

fn leaf_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        other => Some(sorted_json(other)),
    }
}

/// Texts found at `path` inside `value`.
pub(crate) fn texts_at_path(value: &Value, path: &str) -> Vec<String> {
    if path == "$" {
        return vec![sorted_json(value)];
    }
    let mut cur: Vec<&Value> = vec![value];
    for tok in tokenize(path) {
        let mut next: Vec<&Value> = Vec::new();
        for v in cur {
            if tok == "[*]" || tok == "*" {
                match v {
                    Value::Array(a) => next.extend(a.iter()),
                    Value::Object(m) => next.extend(m.values()),
                    _ => {}
                }
            } else if let Some(idx) = tok.strip_prefix('[').and_then(|t| t.strip_suffix(']')).and_then(|t| t.parse::<i64>().ok()) {
                if let Value::Array(a) = v {
                    let i = if idx < 0 { a.len() as i64 + idx } else { idx };
                    if i >= 0 {
                        if let Some(x) = a.get(i as usize) {
                            next.push(x);
                        }
                    }
                }
            } else if let Value::Object(m) = v {
                if let Some(x) = m.get(&tok) {
                    next.push(x);
                }
            }
        }
        cur = next;
    }
    cur.into_iter().filter_map(leaf_text).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

fn compare(iv: &Value, fv: &Value) -> Result<bool, GraphError> {
    match fv {
        Value::Object(m) if m.keys().any(|k| k.starts_with('$')) => {
            for (op, operand) in m {
                let num = |v: &Value| v.as_f64();
                let ok = match op.as_str() {
                    "$eq" => iv == operand,
                    "$ne" => iv != operand,
                    "$gt" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a > b),
                    "$gte" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a >= b),
                    "$lt" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a < b),
                    "$lte" => matches!((num(iv), num(operand)), (Some(a), Some(b)) if a <= b),
                    other => return Err(GraphError::Store(format!("Unsupported operator: {other}"))),
                };
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Value::Object(m) => {
            let Value::Object(iobj) = iv else { return Ok(false) };
            for (k, f) in m {
                if !compare(iobj.get(k).unwrap_or(&Value::Null), f)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Value::Array(a) => {
            let Value::Array(ia) = iv else { return Ok(false) };
            if ia.len() != a.len() {
                return Ok(false);
            }
            for (x, y) in ia.iter().zip(a) {
                if !compare(x, y)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        scalar => Ok(iv == scalar),
    }
}

fn matches_filter(value: &Value, filter: &Map<String, Value>) -> Result<bool, GraphError> {
    for (k, fv) in filter {
        if !compare(value.get(k).unwrap_or(&Value::Null), fv)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn does_match(ns: &[String], path: &[String], suffix: bool) -> bool {
    if ns.len() < path.len() {
        return false;
    }
    let part = if suffix { &ns[ns.len() - path.len()..] } else { &ns[..path.len()] };
    part.iter().zip(path).all(|(a, b)| b == "*" || a == b)
}

#[async_trait]
impl BaseStore for InMemoryStore {
    fn supports_ttl(&self) -> bool {
        true
    }

    fn ttl_config(&self) -> Option<&TTLConfig> {
        self.ttl.as_ref()
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>, GraphError> {
        self.get_with_refresh(namespace, key, None).await
    }

    async fn get_with_refresh(&self, namespace: &[String], key: &str, refresh_ttl: Option<bool>) -> Result<Option<Item>, GraphError> {
        let now = self.clock.now();
        let refresh = resolve_refresh(self.ttl.as_ref(), refresh_ttl);
        let mut d = self.data.lock();
        let Some(e) = d.items.get_mut(namespace).and_then(|m| m.get_mut(key)) else { return Ok(None) };
        if e.expired(now) && self.omit_expired() {
            return Ok(None);
        }
        if refresh && !e.expired(now) {
            if let Some(m) = e.ttl_minutes {
                e.expires_at = Some(expiry_after(now, m));
            }
        }
        Ok(Some(e.item.clone()))
    }

    async fn put(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>) -> Result<(), GraphError> {
        self.put_with_ttl(namespace, key, value, index, PutTtl::Default).await
    }

    async fn sweep_ttl(&self) -> Result<usize, GraphError> {
        let now = self.clock.now();
        let mut d = self.data.lock();
        let mut removed: Vec<(Ns, String)> = Vec::new();
        for (ns, m) in d.items.iter_mut() {
            let dead: Vec<String> = m.iter().filter(|(_, e)| e.expired(now)).map(|(k, _)| k.clone()).collect();
            for k in dead {
                m.shift_remove(&k);
                removed.push((ns.clone(), k));
            }
        }
        d.items.retain(|_, m| !m.is_empty());
        for k in &removed {
            d.vectors.remove(k);
        }
        Ok(removed.len())
    }

    async fn put_with_ttl(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>, ttl: PutTtl) -> Result<(), GraphError> {
        validate_namespace(namespace)?;
        if !value.is_object() {
            return Err(GraphError::Store("Value must be a JSON object".into()));
        }
        let ttl_minutes = resolve_put_ttl(self.ttl.as_ref(), ttl)?;
        // compute embeddings first (no lock across await)
        let mut vectors: Vec<(String, Vec<f32>)> = Vec::new();
        if let Some(cfg) = &self.index {
            let fields: Option<Vec<String>> = match &index {
                Some(PutIndex::Disabled) => None,
                Some(PutIndex::Fields(f)) => Some(f.clone()),
                None => Some(cfg.fields.clone()),
            };
            if let Some(fields) = fields {
                let mut names = Vec::new();
                let mut texts = Vec::new();
                for f in &fields {
                    let found = texts_at_path(&value, f);
                    if found.len() > 1 {
                        for (i, t) in found.into_iter().enumerate() {
                            names.push(format!("{f}.{i}"));
                            texts.push(t);
                        }
                    } else if let Some(t) = found.into_iter().next() {
                        names.push(f.clone());
                        texts.push(t);
                    }
                }
                if !texts.is_empty() {
                    let res = cfg
                        .embedder
                        .embed(&texts, EmbedPurpose::Document, &ExecutionContext::new())
                        .await
                        .map_err(|e| GraphError::Store(e.to_string()))?;
                    if res.vectors.len() != texts.len() {
                        return Err(GraphError::Store("embedding model returned a different number of vectors".into()));
                    }
                    vectors = names.into_iter().zip(res.vectors).collect();
                }
            }
        }
        let now = self.clock.now();
        let mut d = self.data.lock();
        let item = Item { namespace: namespace.to_vec(), key: key.to_string(), value, created_at: now, updated_at: now };
        let entry = Entry { item, ttl_minutes, expires_at: ttl_minutes.map(|m| expiry_after(now, m)) };
        d.items.entry(namespace.to_vec()).or_default().insert(key.to_string(), entry);
        d.vectors.remove(&(namespace.to_vec(), key.to_string()));
        if !vectors.is_empty() {
            d.vectors.insert((namespace.to_vec(), key.to_string()), vectors);
        }
        Ok(())
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<(), GraphError> {
        let mut d = self.data.lock();
        if let Some(m) = d.items.get_mut(namespace) {
            m.shift_remove(key);
            if m.is_empty() {
                d.items.shift_remove(namespace);
            }
        }
        d.vectors.remove(&(namespace.to_vec(), key.to_string()));
        Ok(())
    }

    async fn search(&self, namespace_prefix: &[String], options: SearchOptions) -> Result<Vec<SearchItem>, GraphError> {
        self.search_with_refresh(namespace_prefix, options, None).await
    }

    async fn search_with_refresh(&self, namespace_prefix: &[String], options: SearchOptions, refresh_ttl: Option<bool>) -> Result<Vec<SearchItem>, GraphError> {
        let query_vec = match (&options.query, &self.index) {
            (Some(q), Some(cfg)) => {
                Some(cfg.embedder.embed_query(q, &ExecutionContext::new()).await.map_err(|e| GraphError::Store(e.to_string()))?)
            }
            _ => None,
        };
        let now = self.clock.now();
        let refresh = resolve_refresh(self.ttl.as_ref(), refresh_ttl);
        let mut d = self.data.lock();
        let out = {
            let mut candidates: Vec<&Item> = Vec::new();
            for (ns, m) in &d.items {
                if ns.len() < namespace_prefix.len() || ns[..namespace_prefix.len()] != *namespace_prefix {
                    continue;
                }
                for e in m.values() {
                    if !self.live(e, now) {
                        continue;
                    }
                    if let Some(f) = &options.filter {
                        if !matches_filter(&e.item.value, f)? {
                            continue;
                        }
                    }
                    candidates.push(&e.item);
                }
            }
            match query_vec {
                None => candidates.into_iter().skip(options.offset).take(options.limit).map(|i| SearchItem { item: i.clone(), score: None }).collect::<Vec<_>>(),
                Some(qv) => {
                    let mut scored: Vec<(f64, &Item)> = Vec::new();
                    let mut unscored: Vec<&Item> = Vec::new();
                    for item in candidates {
                        match d.vectors.get(&(item.namespace.clone(), item.key.clone())) {
                            Some(vs) if !vs.is_empty() => {
                                let best = vs.iter().map(|(_, v)| cosine(&qv, v)).fold(f64::NEG_INFINITY, f64::max);
                                scored.push((best, item));
                            }
                            _ => unscored.push(item),
                        }
                    }
                    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    let mut out: Vec<SearchItem> = scored.into_iter().map(|(s, i)| SearchItem { item: i.clone(), score: Some(s) }).collect();
                    out.extend(unscored.into_iter().map(|i| SearchItem { item: i.clone(), score: None }));
                    out.into_iter().skip(options.offset).take(options.limit).collect()
                }
            }
        };
        if refresh {
            for si in &out {
                if let Some(e) = d.items.get_mut(&si.item.namespace).and_then(|m| m.get_mut(&si.item.key)) {
                    if let Some(m) = e.ttl_minutes {
                        e.expires_at = Some(expiry_after(now, m));
                    }
                }
            }
        }
        Ok(out)
    }

    async fn list_namespaces(&self, options: ListNamespacesOptions) -> Result<Vec<Vec<String>>, GraphError> {
        let now = self.clock.now();
        let d = self.data.lock();
        let mut out: Vec<Vec<String>> = Vec::new();
        for (ns, m) in &d.items {
            if !m.values().any(|e| self.live(e, now)) {
                continue;
            }
            if let Some(p) = &options.prefix {
                if !does_match(ns, p, false) {
                    continue;
                }
            }
            if let Some(s) = &options.suffix {
                if !does_match(ns, s, true) {
                    continue;
                }
            }
            let ns = match options.max_depth {
                Some(n) => ns[..n.min(ns.len())].to_vec(),
                None => ns.clone(),
            };
            if !out.contains(&ns) {
                out.push(ns);
            }
        }
        out.sort();
        Ok(out.into_iter().skip(options.offset).take(options.limit).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::EmbeddingResult;
    use serde_json::json;

    struct Fake;

    #[async_trait]
    impl EmbeddingModel for Fake {
        fn model_id(&self) -> &str {
            "fake"
        }
        async fn embed(&self, texts: &[String], _p: EmbedPurpose, _c: &ExecutionContext) -> nexura_core::Result<EmbeddingResult> {
            // bag-of-keywords embedding: [cat, dog, car]
            let vectors = texts
                .iter()
                .map(|t| {
                    let t = t.to_lowercase();
                    vec![f32::from(u8::from(t.contains("cat"))), f32::from(u8::from(t.contains("dog"))), f32::from(u8::from(t.contains("car")))]
                })
                .collect();
            Ok(EmbeddingResult { vectors, usage: None, model: None })
        }
    }

    fn ns(p: &[&str]) -> Vec<String> {
        p.iter().map(|s| s.to_string()).collect()
    }

    #[tokio::test]
    async fn crud_and_prefix_search_with_filters() {
        let s = InMemoryStore::new();
        s.put(&ns(&["users", "a"]), "k1", json!({"age": 30, "tags": ["x"], "meta": {"c": "u"}}), None).await.unwrap();
        s.put(&ns(&["users", "b"]), "k2", json!({"age": 20}), None).await.unwrap();
        s.put(&ns(&["usersx"]), "k3", json!({"age": 99}), None).await.unwrap();
        assert_eq!(s.get(&ns(&["users", "a"]), "k1").await.unwrap().unwrap().value["age"], 30);
        // exact label prefix, not string prefix
        let r = s.search(&ns(&["users"]), SearchOptions::default()).await.unwrap();
        assert_eq!(r.len(), 2);
        let r = s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"age": {"$gt": 25}}))).await.unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].item.key, "k1");
        let r = s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"meta": {"c": "u"}}))).await.unwrap();
        assert_eq!(r.len(), 1);
        let r = s.search(&ns(&["users"]), SearchOptions::default().limit(1).offset(1)).await.unwrap();
        assert_eq!(r[0].item.key, "k2");
        assert!(s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"age": {"$bogus": 1}}))).await.is_err());
        s.delete(&ns(&["users", "a"]), "k1").await.unwrap();
        assert!(s.get(&ns(&["users", "a"]), "k1").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn namespace_validation() {
        let s = InMemoryStore::new();
        assert!(s.put(&[], "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["a.b"]), "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["langgraph"]), "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["a"]), "k", json!(1), None).await.is_err());
    }

    #[tokio::test]
    async fn list_namespaces_prefix_suffix_depth() {
        let s = InMemoryStore::new();
        for n in [&["a", "b", "c"][..], &["a", "b", "d"], &["a", "x"], &["z"]] {
            s.put(&ns(n), "k", json!({}), None).await.unwrap();
        }
        let all = s.list_namespaces(ListNamespacesOptions::default()).await.unwrap();
        assert_eq!(all.len(), 4);
        let p = s.list_namespaces(ListNamespacesOptions { prefix: Some(ns(&["a", "*"])), ..Default::default() }).await.unwrap();
        assert_eq!(p.len(), 3);
        let sfx = s.list_namespaces(ListNamespacesOptions { suffix: Some(ns(&["d"])), ..Default::default() }).await.unwrap();
        assert_eq!(sfx, vec![ns(&["a", "b", "d"])]);
        let depth = s.list_namespaces(ListNamespacesOptions { max_depth: Some(2), ..Default::default() }).await.unwrap();
        assert_eq!(depth, vec![ns(&["a", "b"]), ns(&["a", "x"]), ns(&["z"])]);
    }

    #[tokio::test]
    async fn vector_search_ranks_by_cosine_and_dedupes() {
        let s = InMemoryStore::with_index(IndexConfig::new(Arc::new(Fake)).with_fields(["text", "extra"]));
        s.put(&ns(&["m"]), "cat", json!({"text": "my cat"}), None).await.unwrap();
        s.put(&ns(&["m"]), "dog", json!({"text": "a dog", "extra": "cat dog"}), None).await.unwrap();
        s.put(&ns(&["m"]), "car", json!({"text": "fast car"}), None).await.unwrap();
        s.put(&ns(&["m"]), "plain", json!({"text": "ignored cat"}), Some(PutIndex::Disabled)).await.unwrap();
        let r = s.search(&ns(&["m"]), SearchOptions::default().query("cat")).await.unwrap();
        assert_eq!(r[0].item.key, "cat");
        assert!((r[0].score.unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(r[1].item.key, "dog"); // best vector of dog ("cat dog") wins, deduped
        assert_eq!(r.iter().filter(|x| x.item.key == "dog").count(), 1);
        assert_eq!(r.last().unwrap().item.key, "plain");
        assert!(r.last().unwrap().score.is_none());
    }

    #[test]
    fn path_extraction() {
        let v = json!({"a": {"b": ["x", "y"]}, "n": 3});
        assert_eq!(texts_at_path(&v, "a.b[*]"), vec!["x", "y"]);
        assert_eq!(texts_at_path(&v, "a.b[-1]"), vec!["y"]);
        assert_eq!(texts_at_path(&v, "n"), vec!["3"]);
        assert_eq!(texts_at_path(&v, "$"), vec![r#"{"a":{"b":["x","y"]},"n":3}"#]);
    }
}
