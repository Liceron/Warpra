//! Documents, vector records, a portable metadata filter and the [`VectorStore`] trait.
//!
//! Backends (Qdrant, pgvector, Chroma, Pinecone, ...) translate [`Filter`] into their native
//! dialect; [`Filter::matches`] is the reference semantics every backend must agree with
//! (used by in-memory stores and conformance tests).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{NexuraError, Result};

/// A text document with metadata (LangChain `Document`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Document {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub page_content: String,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

impl Document {
    pub fn new(content: impl Into<String>) -> Self {
        Self { id: None, page_content: content.into(), metadata: Map::new() }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_metadata(mut self, k: impl Into<String>, v: Value) -> Self {
        self.metadata.insert(k.into(), v);
        self
    }
}

/// Distance metric of a collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    #[default]
    Cosine,
    Dot,
    Euclidean,
}

impl DistanceMetric {
    /// Similarity score where larger is better: cosine similarity, dot product, or
    /// `1 / (1 + l2_distance)` for Euclidean.
    pub fn score(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            DistanceMetric::Cosine => {
                let (dot, na, nb) = dot_norms(a, b);
                if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
            }
            DistanceMetric::Dot => dot_norms(a, b).0,
            DistanceMetric::Euclidean => {
                let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
                1.0 / (1.0 + d)
            }
        }
    }
}

/// Lanes of the vectorisable reductions in [`dot_norms`].
const LANES: usize = 8;

/// `(a·b, a·a, b·b)` over the common length, accumulated in [`LANES`] independent lanes so the
/// compiler vectorises the loop (a single running f32 sum is a serial dependency chain).
pub fn dot_norms(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut dot, mut na, mut nb) = ([0f32; LANES], [0f32; LANES], [0f32; LANES]);
    let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..LANES {
            dot[i] += x[i] * y[i];
            na[i] += x[i] * x[i];
            nb[i] += y[i] * y[i];
        }
    }
    let (mut d, mut sa, mut sb) = (dot.iter().sum::<f32>(), na.iter().sum::<f32>(), nb.iter().sum::<f32>());
    for (x, y) in ra.iter().zip(rb) {
        d += x * y;
        sa += x * x;
        sb += y * y;
    }
    (d, sa, sb)
}

/// Collection configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollectionConfig {
    pub name: String,
    pub dimensions: usize,
    #[serde(default)]
    pub metric: DistanceMetric,
}

impl CollectionConfig {
    pub fn new(name: impl Into<String>, dimensions: usize) -> Self {
        Self { name: name.into(), dimensions, metric: DistanceMetric::Cosine }
    }
}

/// A stored vector with its text and metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    pub id: String,
    pub vector: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

impl VectorRecord {
    pub fn new(id: impl Into<String>, vector: Vec<f32>) -> Self {
        Self { id: id.into(), vector, text: None, metadata: Map::new() }
    }

    pub fn with_text(mut self, t: impl Into<String>) -> Self {
        self.text = Some(t.into());
        self
    }

    pub fn with_metadata(mut self, m: Map<String, Value>) -> Self {
        self.metadata = m;
        self
    }

    pub fn to_document(&self) -> Document {
        Document { id: Some(self.id.clone()), page_content: self.text.clone().unwrap_or_default(), metadata: self.metadata.clone() }
    }
}

/// Portable metadata filter. Field names may use dots for nested objects (`"a.b"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Filter {
    Eq { field: String, value: Value },
    Ne { field: String, value: Value },
    In { field: String, values: Vec<Value> },
    Nin { field: String, values: Vec<Value> },
    Gt { field: String, value: f64 },
    Gte { field: String, value: f64 },
    Lt { field: String, value: f64 },
    Lte { field: String, value: f64 },
    /// Field present and not null.
    Exists { field: String },
    /// Array field contains the value, or string field contains the substring.
    Contains { field: String, value: Value },
    And { filters: Vec<Filter> },
    Or { filters: Vec<Filter> },
    Not { filter: Box<Filter> },
}

fn lookup<'a>(meta: &'a Map<String, Value>, field: &str) -> Option<&'a Value> {
    if let Some(v) = meta.get(field) {
        return Some(v);
    }
    let mut parts = field.split('.');
    let mut cur = meta.get(parts.next()?)?;
    for p in parts {
        cur = cur.as_object()?.get(p)?;
    }
    Some(cur)
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) if a.is_number() && b.is_number() => x == y,
        _ => a == b,
    }
}

impl Filter {
    pub fn eq(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Eq { field: field.into(), value: value.into() }
    }

    pub fn and(filters: Vec<Filter>) -> Self {
        Filter::And { filters }
    }

    pub fn or(filters: Vec<Filter>) -> Self {
        Filter::Or { filters }
    }

    /// Reference semantics.
    pub fn matches(&self, meta: &Map<String, Value>) -> bool {
        match self {
            Filter::Eq { field, value } => lookup(meta, field).is_some_and(|v| values_equal(v, value)),
            Filter::Ne { field, value } => !lookup(meta, field).is_some_and(|v| values_equal(v, value)),
            Filter::In { field, values } => {
                lookup(meta, field).is_some_and(|v| values.iter().any(|x| values_equal(v, x)))
            }
            Filter::Nin { field, values } => {
                !lookup(meta, field).is_some_and(|v| values.iter().any(|x| values_equal(v, x)))
            }
            Filter::Gt { field, value } => lookup(meta, field).and_then(Value::as_f64).is_some_and(|v| v > *value),
            Filter::Gte { field, value } => lookup(meta, field).and_then(Value::as_f64).is_some_and(|v| v >= *value),
            Filter::Lt { field, value } => lookup(meta, field).and_then(Value::as_f64).is_some_and(|v| v < *value),
            Filter::Lte { field, value } => lookup(meta, field).and_then(Value::as_f64).is_some_and(|v| v <= *value),
            Filter::Exists { field } => lookup(meta, field).is_some_and(|v| !v.is_null()),
            Filter::Contains { field, value } => match lookup(meta, field) {
                Some(Value::Array(a)) => a.iter().any(|x| values_equal(x, value)),
                Some(Value::String(s)) => value.as_str().is_some_and(|sub| s.contains(sub)),
                _ => false,
            },
            Filter::And { filters } => filters.iter().all(|f| f.matches(meta)),
            Filter::Or { filters } => filters.iter().any(|f| f.matches(meta)),
            Filter::Not { filter } => !filter.matches(meta),
        }
    }

    /// Parse a Mongo/Chroma/LangChain-style filter dict:
    /// `{"a": 1}` (eq), `{"a": {"$in": [..]}}`, `{"$and": [..]}`, `{"$or": [..]}`, `{"$not": {..}}`.
    /// Operators: `$eq $ne $in $nin $gt $gte $lt $lte $exists $contains`.
    pub fn from_json(v: &Value) -> Result<Filter> {
        let obj = v.as_object().ok_or_else(|| NexuraError::validation("filter must be a JSON object"))?;
        let mut parts = Vec::new();
        for (k, val) in obj {
            match k.as_str() {
                "$and" | "$or" => {
                    let arr = val.as_array().ok_or_else(|| NexuraError::validation(format!("{k} expects an array")))?;
                    let fs = arr.iter().map(Filter::from_json).collect::<Result<Vec<_>>>()?;
                    parts.push(if k == "$and" { Filter::And { filters: fs } } else { Filter::Or { filters: fs } });
                }
                "$not" => parts.push(Filter::Not { filter: Box::new(Filter::from_json(val)?) }),
                field if field.starts_with('$') => {
                    return Err(NexuraError::validation(format!("unknown top-level operator {field}")));
                }
                field => match val {
                    Value::Object(ops) if ops.keys().all(|o| o.starts_with('$')) && !ops.is_empty() => {
                        for (op, arg) in ops {
                            parts.push(Self::op(field, op, arg)?);
                        }
                    }
                    other => parts.push(Filter::Eq { field: field.into(), value: other.clone() }),
                },
            }
        }
        Ok(if parts.len() == 1 { parts.pop().expect("one") } else { Filter::And { filters: parts } })
    }

    fn op(field: &str, op: &str, arg: &Value) -> Result<Filter> {
        let f = field.to_string();
        let num = |a: &Value| a.as_f64().ok_or_else(|| NexuraError::validation(format!("{op} expects a number")));
        let arr = |a: &Value| {
            a.as_array().cloned().ok_or_else(|| NexuraError::validation(format!("{op} expects an array")))
        };
        Ok(match op {
            "$eq" => Filter::Eq { field: f, value: arg.clone() },
            "$ne" => Filter::Ne { field: f, value: arg.clone() },
            "$in" => Filter::In { field: f, values: arr(arg)? },
            "$nin" => Filter::Nin { field: f, values: arr(arg)? },
            "$gt" => Filter::Gt { field: f, value: num(arg)? },
            "$gte" => Filter::Gte { field: f, value: num(arg)? },
            "$lt" => Filter::Lt { field: f, value: num(arg)? },
            "$lte" => Filter::Lte { field: f, value: num(arg)? },
            "$exists" => {
                if arg.as_bool().unwrap_or(true) {
                    Filter::Exists { field: f }
                } else {
                    Filter::Not { filter: Box::new(Filter::Exists { field: f }) }
                }
            }
            "$contains" => Filter::Contains { field: f, value: arg.clone() },
            other => return Err(NexuraError::validation(format!("unknown filter operator {other}"))),
        })
    }
}

/// A similarity search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchQuery {
    pub vector: Vec<f32>,
    pub top_k: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<Filter>,
    /// Drop results scoring below this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_score: Option<f32>,
    #[serde(default)]
    pub include_vectors: bool,
}

impl VectorSearchQuery {
    pub fn new(vector: Vec<f32>, top_k: usize) -> Self {
        Self { vector, top_k, filter: None, min_score: None, include_vectors: false }
    }

    pub fn with_filter(mut self, f: Filter) -> Self {
        self.filter = Some(f);
        self
    }
}

/// A search hit. Higher `score` is more similar (see [`DistanceMetric::score`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchResult {
    pub record: VectorRecord,
    pub score: f32,
}

/// A vector database client.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Backend name, e.g. `qdrant`.
    fn backend(&self) -> &'static str;

    /// Create the collection if missing (idempotent). Errors on dimension mismatch with an
    /// existing collection when the backend can tell.
    async fn ensure_collection(&self, config: &CollectionConfig) -> Result<()>;

    async fn delete_collection(&self, name: &str) -> Result<()>;

    async fn collection_exists(&self, name: &str) -> Result<bool>;

    /// Insert or replace records by id. Returns the number written.
    async fn upsert(&self, collection: &str, records: Vec<VectorRecord>) -> Result<usize>;

    async fn search(&self, collection: &str, query: &VectorSearchQuery) -> Result<Vec<VectorSearchResult>>;

    async fn get(&self, collection: &str, ids: &[String]) -> Result<Vec<VectorRecord>>;

    /// Delete by id. Returns the number of ids requested for deletion that the backend
    /// acknowledged (backends that cannot tell return `ids.len()`).
    async fn delete(&self, collection: &str, ids: &[String]) -> Result<usize>;

    /// Count records, optionally filtered.
    async fn count(&self, collection: &str, filter: Option<&Filter>) -> Result<usize>;
}

/// Validate that all records share the given dimensionality and have non-empty ids.
pub fn validate_records(records: &[VectorRecord], dims: Option<usize>) -> Result<()> {
    for r in records {
        if r.id.is_empty() {
            return Err(NexuraError::validation("vector record id must not be empty"));
        }
        if let Some(d) = dims {
            if r.vector.len() != d {
                return Err(NexuraError::DimensionMismatch { expected: d, actual: r.vector.len() });
            }
        }
        if r.vector.iter().any(|x| !x.is_finite()) {
            return Err(NexuraError::validation(format!("record {} has non-finite vector values", r.id)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn filter_from_json_and_matches() {
        let f = Filter::from_json(&json!({"lang": "en", "year": {"$gte": 2020}, "$or": [{"tag": {"$in": ["a","b"]}}, {"x.y": 1}]})).unwrap();
        assert!(f.matches(&meta(json!({"lang":"en","year":2021,"tag":"a"}))));
        assert!(f.matches(&meta(json!({"lang":"en","year":2021,"x":{"y":1}}))));
        assert!(!f.matches(&meta(json!({"lang":"en","year":2019,"tag":"a"}))));
        assert!(!f.matches(&meta(json!({"lang":"fr","year":2021,"tag":"a"}))));
    }

    #[test]
    fn numeric_equality_is_type_tolerant() {
        assert!(Filter::eq("n", 1).matches(&meta(json!({"n": 1.0}))));
        assert!(Filter::from_json(&json!({"t": {"$contains": "x"}})).unwrap().matches(&meta(json!({"t": ["x","y"]}))));
        assert!(Filter::from_json(&json!({"t": {"$exists": false}})).unwrap().matches(&meta(json!({}))));
    }

    #[test]
    fn metrics() {
        assert!((DistanceMetric::Cosine.score(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert_eq!(DistanceMetric::Euclidean.score(&[0.0], &[0.0]), 1.0);
    }

    #[test]
    fn validates_dims() {
        let r = vec![VectorRecord::new("a", vec![1.0, 2.0])];
        assert!(validate_records(&r, Some(3)).is_err());
        assert!(validate_records(&r, Some(2)).is_ok());
    }
}
