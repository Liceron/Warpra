//! [`CachingModel`]: exact-request response caching with a pluggable [`ResponseCache`].

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::{stream, StreamExt};
use nexura_core::canonical::canonical_digest;
use nexura_core::{
    collect_stream, BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, ProviderCapabilities, Result,
    StreamDelta, Usage,
};
use parking_lot::Mutex;
use tokio::time::Instant;

use crate::util::response_to_deltas;

/// Storage for cached model responses, keyed by an opaque request digest.
///
/// Implement this to back the cache with Redis, SQLite and so on. Errors from a cache never fail a
/// model call: a failing `get` is treated as a miss and a failing `put` is logged and ignored.
#[async_trait]
pub trait ResponseCache: Send + Sync {
    /// The cached response for `key`, if present and fresh.
    async fn get(&self, key: &str) -> Result<Option<ModelResponse>>;
    /// Store `response` under `key`.
    async fn put(&self, key: &str, response: &ModelResponse) -> Result<()>;
    /// Drop everything.
    async fn clear(&self) -> Result<()>;
}

struct Entry {
    response: ModelResponse,
    expires: Option<Instant>,
    tick: u64,
}

#[derive(Default)]
struct MemoryInner {
    map: HashMap<String, Entry>,
    order: BTreeMap<u64, String>,
    tick: u64,
}

/// An in-memory LRU cache with optional per-entry TTL (measured on tokio time).
pub struct MemoryCache {
    capacity: usize,
    ttl: Option<Duration>,
    inner: Mutex<MemoryInner>,
}

impl MemoryCache {
    /// A cache holding at most `capacity` entries (minimum 1); the least recently used is evicted.
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), ttl: None, inner: Mutex::new(MemoryInner::default()) }
    }

    /// Entries expire this long after being stored.
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    /// Entries currently stored (expired ones are only dropped when touched or evicted).
    pub fn len(&self) -> usize {
        self.inner.lock().map.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl ResponseCache for MemoryCache {
    async fn get(&self, key: &str) -> Result<Option<ModelResponse>> {
        let mut g = self.inner.lock();
        let now = Instant::now();
        let expired = match g.map.get(key) {
            None => return Ok(None),
            Some(e) => e.expires.is_some_and(|x| now >= x),
        };
        if expired {
            if let Some(e) = g.map.remove(key) {
                g.order.remove(&e.tick);
            }
            return Ok(None);
        }
        g.tick += 1;
        let tick = g.tick;
        let (old, response) = {
            let e = g.map.get_mut(key).expect("checked above");
            let old = std::mem::replace(&mut e.tick, tick);
            (old, e.response.clone())
        };
        g.order.remove(&old);
        g.order.insert(tick, key.to_string());
        Ok(Some(response))
    }

    async fn put(&self, key: &str, response: &ModelResponse) -> Result<()> {
        let mut g = self.inner.lock();
        g.tick += 1;
        let tick = g.tick;
        let expires = self.ttl.map(|t| Instant::now() + t);
        if let Some(old) = g.map.insert(key.to_string(), Entry { response: response.clone(), expires, tick }) {
            g.order.remove(&old.tick);
        }
        g.order.insert(tick, key.to_string());
        while g.map.len() > self.capacity {
            let Some((_, oldest)) = g.order.pop_first() else { break };
            g.map.remove(&oldest);
        }
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        let mut g = self.inner.lock();
        g.map.clear();
        g.order.clear();
        Ok(())
    }
}

/// Hit and miss counters of a [`CachingModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    /// Requests answered from the cache.
    pub hits: u64,
    /// Requests that went to the wrapped model.
    pub misses: u64,
}

type SkipFn = Arc<dyn Fn(&GenerationRequest) -> bool + Send + Sync>;

/// Caches successful responses of the wrapped model by exact request.
///
/// The key is the canonical-JSON SHA-256 of the model id and the request, ignoring fields that do
/// not change the answer (`timeout`, `extra_headers` and the provider prompt-cache hint `cache`).
/// Errors are never cached. A hit returns the stored response with its usage replaced by zero tokens
/// (the call cost nothing), so ledgers and budgets *outside* this wrapper do not double count; place
/// the cache outside [`crate::BudgetedModel`] and [`crate::RetryingModel`] so hits skip admission
/// and retries entirely.
///
/// `stream` replays a hit as a realistic delta sequence; on a miss it passes the stream through and,
/// if it ends cleanly, caches the assembled response. Sampling with temperature above zero is not
/// deterministic: use [`skip_when`](Self::skip_when) to bypass the cache for such requests.
pub struct CachingModel<M> {
    inner: M,
    cache: Arc<dyn ResponseCache>,
    skip: Option<SkipFn>,
    cache_streams: bool,
    replay_chunk: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl<M: ChatModel> CachingModel<M> {
    /// Wrap `inner` with `cache`.
    pub fn new(inner: M, cache: Arc<dyn ResponseCache>) -> Self {
        Self { inner, cache, skip: None, cache_streams: true, replay_chunk: 24, hits: AtomicU64::new(0), misses: AtomicU64::new(0) }
    }

    /// Bypass the cache (neither read nor write) for requests where `f` returns true.
    pub fn skip_when(mut self, f: impl Fn(&GenerationRequest) -> bool + Send + Sync + 'static) -> Self {
        self.skip = Some(Arc::new(f));
        self
    }

    /// Whether streamed responses are cached too (default true).
    pub fn cache_streams(mut self, yes: bool) -> Self {
        self.cache_streams = yes;
        self
    }

    /// Characters per text chunk when replaying a hit as a stream (default 24).
    pub fn replay_chunk_size(mut self, n: usize) -> Self {
        self.replay_chunk = n.max(1);
        self
    }

    /// Hit and miss counts so far.
    pub fn stats(&self) -> CacheStats {
        CacheStats { hits: self.hits.load(Ordering::Relaxed), misses: self.misses.load(Ordering::Relaxed) }
    }

    /// The cache key a request maps to.
    pub fn key_for(&self, request: &GenerationRequest) -> Result<String> {
        let mut r = request.clone();
        r.timeout = None;
        r.extra_headers.clear();
        r.cache = None;
        canonical_digest(&serde_json::json!({ "model": self.inner.model_id(), "request": r }))
    }

    fn bypass(&self, request: &GenerationRequest) -> bool {
        self.skip.as_ref().is_some_and(|f| f(request))
    }

    async fn lookup(&self, key: &str) -> Option<ModelResponse> {
        match self.cache.get(key).await {
            Ok(Some(mut r)) => {
                r.usage = Some(Usage::new(0, 0));
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(r)
            }
            Ok(None) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(e) => {
                tracing::warn!(error = %e, "response cache lookup failed; treating as a miss");
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }
}

async fn store(cache: &dyn ResponseCache, key: &str, response: &ModelResponse) {
    if let Err(e) = cache.put(key, response).await {
        tracing::warn!(error = %e, "response cache store failed");
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for CachingModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        if self.bypass(&request) {
            return self.inner.generate(request, ctx).await;
        }
        let key = self.key_for(&request)?;
        if let Some(hit) = self.lookup(&key).await {
            return Ok(hit);
        }
        let resp = self.inner.generate(request, ctx).await?;
        store(self.cache.as_ref(), &key, &resp).await;
        Ok(resp)
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        if self.bypass(&request) || !self.cache_streams {
            return self.inner.stream(request, ctx).await;
        }
        let key = self.key_for(&request)?;
        if let Some(hit) = self.lookup(&key).await {
            let deltas = response_to_deltas(&hit, self.replay_chunk);
            return Ok(Box::pin(stream::iter(deltas.into_iter().map(Ok))));
        }
        let mut inner = self.inner.stream(request, ctx).await?;
        let cache = self.cache.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let mut seen: Vec<StreamDelta> = Vec::new();
            while let Some(item) = inner.next().await {
                let d = item?;
                seen.push(d.clone());
                yield d;
            }
            if let Ok(resp) = collect_stream(Box::pin(stream::iter(seen.into_iter().map(Ok)))).await {
                store(cache.as_ref(), &key, &resp).await;
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use nexura_core::{Message, NexuraError, ToolCall};
    use serde_json::json;

    fn req(text: &str) -> GenerationRequest {
        GenerationRequest::new(vec![Message::user(text)])
    }

    fn cached(fake: Arc<FakeChatModel>, cap: usize) -> CachingModel<Arc<FakeChatModel>> {
        CachingModel::new(fake, Arc::new(MemoryCache::new(cap)))
    }

    #[tokio::test]
    async fn second_identical_request_is_a_hit() {
        let fake = Arc::new(FakeChatModel::new([Response::text("first").with_tokens(10, 5), Response::text("second")]));
        let m = cached(fake.clone(), 8);
        let ctx = ExecutionContext::new();
        let a = m.generate(req("q"), &ctx).await.unwrap();
        let b = m.generate(req("q"), &ctx).await.unwrap();
        assert_eq!(a.message.text(), "first");
        assert_eq!(b.message.text(), "first");
        assert_eq!(a.usage, Some(Usage::new(10, 5)));
        assert_eq!(b.usage, Some(Usage::new(0, 0)), "a hit costs nothing");
        assert_eq!(fake.call_count(), 1);
        assert_eq!(m.stats(), CacheStats { hits: 1, misses: 1 });
        // a different request misses
        assert_eq!(m.generate(req("other"), &ctx).await.unwrap().message.text(), "second");
        assert_eq!(fake.call_count(), 2);
    }

    #[tokio::test]
    async fn key_ignores_timeout_and_headers_but_not_settings() {
        let fake = Arc::new(FakeChatModel::always("x"));
        let m = cached(fake, 8);
        let mut a = req("q");
        let mut b = req("q");
        b.timeout = Some(Duration::from_secs(3));
        b.extra_headers.insert("x-trace".into(), "1".into());
        assert_eq!(m.key_for(&a).unwrap(), m.key_for(&b).unwrap());
        a.temperature = Some(0.5);
        assert_ne!(m.key_for(&a).unwrap(), m.key_for(&b).unwrap());
        let tools_req = req("q").with_schema("s", json!({"type": "object"}));
        assert_ne!(m.key_for(&tools_req).unwrap(), m.key_for(&b).unwrap());
    }

    #[tokio::test]
    async fn key_includes_model_id() {
        let a = cached(Arc::new(FakeChatModel::always("x").with_model_id("a")), 4);
        let b = cached(Arc::new(FakeChatModel::always("x").with_model_id("b")), 4);
        assert_ne!(a.key_for(&req("q")).unwrap(), b.key_for(&req("q")).unwrap());
    }

    #[tokio::test]
    async fn errors_are_not_cached() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(500), Response::text("ok")]));
        let m = cached(fake.clone(), 4);
        let ctx = ExecutionContext::new();
        assert!(m.generate(req("q"), &ctx).await.is_err());
        assert_eq!(m.generate(req("q"), &ctx).await.unwrap().message.text(), "ok");
        assert_eq!(fake.call_count(), 2);
    }

    #[tokio::test]
    async fn skip_predicate_bypasses_cache() {
        let fake = Arc::new(FakeChatModel::new(["a", "b"]));
        let m = cached(fake.clone(), 4).skip_when(|r| r.temperature.unwrap_or(0.0) > 0.0);
        let ctx = ExecutionContext::new();
        let mut r = req("q");
        r.temperature = Some(0.8);
        assert_eq!(m.generate(r.clone(), &ctx).await.unwrap().message.text(), "a");
        assert_eq!(m.generate(r, &ctx).await.unwrap().message.text(), "b");
        assert_eq!(m.stats(), CacheStats { hits: 0, misses: 0 });
    }

    #[tokio::test]
    async fn tool_call_responses_round_trip() {
        let call = ToolCall::new("c1", "search", json!({"q": "x"}));
        let fake = Arc::new(FakeChatModel::new([Response::tool_calls(vec![call.clone()])]));
        let m = cached(fake.clone(), 4);
        let ctx = ExecutionContext::new();
        m.generate(req("q"), &ctx).await.unwrap();
        let hit = m.generate(req("q"), &ctx).await.unwrap();
        assert_eq!(hit.message.tool_calls, vec![call]);
        assert_eq!(fake.call_count(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn ttl_expires_entries() {
        let cache = MemoryCache::new(4).with_ttl(Duration::from_secs(10));
        let resp = ModelResponse::text("x");
        cache.put("k", &resp).await.unwrap();
        tokio::time::sleep(Duration::from_secs(9)).await;
        assert!(cache.get("k").await.unwrap().is_some());
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(cache.get("k").await.unwrap().is_none());
        assert!(cache.is_empty());
    }

    #[tokio::test]
    async fn lru_evicts_least_recently_used() {
        let cache = MemoryCache::new(2);
        let r = |s: &str| ModelResponse::text(s);
        cache.put("a", &r("a")).await.unwrap();
        cache.put("b", &r("b")).await.unwrap();
        assert!(cache.get("a").await.unwrap().is_some()); // a is now most recent
        cache.put("c", &r("c")).await.unwrap(); // evicts b
        assert!(cache.get("b").await.unwrap().is_none());
        assert!(cache.get("a").await.unwrap().is_some());
        assert!(cache.get("c").await.unwrap().is_some());
        assert_eq!(cache.len(), 2);
        // overwriting keeps size
        cache.put("a", &r("a2")).await.unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get("a").await.unwrap().unwrap().message.text(), "a2");
        cache.clear().await.unwrap();
        assert!(cache.is_empty());
    }

    #[tokio::test]
    async fn stream_miss_populates_cache_then_hit_replays() {
        let fake = Arc::new(FakeChatModel::new([Response::text("a streamed answer that is long").with_tokens(7, 9)]).with_chunk_size(6));
        let m = cached(fake.clone(), 4).replay_chunk_size(10);
        let ctx = ExecutionContext::new();
        let s = m.stream(req("q"), &ctx).await.unwrap();
        assert_eq!(collect_stream(s).await.unwrap().message.text(), "a streamed answer that is long");
        assert_eq!(fake.call_count(), 1);

        let s = m.stream(req("q"), &ctx).await.unwrap();
        let deltas: Vec<_> = s.map(|d| d.unwrap()).collect().await;
        let texts = deltas.iter().filter(|d| matches!(d, StreamDelta::TextDelta { .. })).count();
        assert_eq!(texts, 3, "replayed in 10-char chunks");
        assert_eq!(fake.call_count(), 1, "hit did not call the model");
        assert_eq!(m.stats(), CacheStats { hits: 1, misses: 1 });

        // generate() shares the entry
        assert_eq!(m.generate(req("q"), &ctx).await.unwrap().message.text(), "a streamed answer that is long");
        assert_eq!(fake.call_count(), 1);
    }

    #[tokio::test]
    async fn failed_stream_is_not_cached() {
        let fake = Arc::new(FakeChatModel::new(vec![
            Response::partial_then_error("abcdefgh", || NexuraError::Http("cut".into())),
            Response::text("full"),
        ]));
        let m = cached(fake.clone(), 4);
        let ctx = ExecutionContext::new();
        let s = m.stream(req("q"), &ctx).await.unwrap();
        assert!(collect_stream(s).await.is_err());
        assert_eq!(m.generate(req("q"), &ctx).await.unwrap().message.text(), "full");
        assert_eq!(fake.call_count(), 2);
    }

    #[tokio::test]
    async fn broken_cache_never_fails_calls() {
        struct Broken;
        #[async_trait]
        impl ResponseCache for Broken {
            async fn get(&self, _: &str) -> Result<Option<ModelResponse>> {
                Err(NexuraError::Storage("down".into()))
            }
            async fn put(&self, _: &str, _: &ModelResponse) -> Result<()> {
                Err(NexuraError::Storage("down".into()))
            }
            async fn clear(&self) -> Result<()> {
                Ok(())
            }
        }
        let fake = Arc::new(FakeChatModel::always("fine"));
        let m = CachingModel::new(fake.clone(), Arc::new(Broken));
        let ctx = ExecutionContext::new();
        assert_eq!(m.generate(req("q"), &ctx).await.unwrap().message.text(), "fine");
        assert_eq!(m.generate(req("q"), &ctx).await.unwrap().message.text(), "fine");
        assert_eq!(fake.call_count(), 2);
        assert_eq!(m.stats().misses, 2);
    }

    #[tokio::test]
    async fn stream_caching_can_be_disabled() {
        let fake = Arc::new(FakeChatModel::new(["one", "two"]));
        let m = cached(fake.clone(), 4).cache_streams(false);
        let ctx = ExecutionContext::new();
        collect_stream(m.stream(req("q"), &ctx).await.unwrap()).await.unwrap();
        collect_stream(m.stream(req("q"), &ctx).await.unwrap()).await.unwrap();
        assert_eq!(fake.call_count(), 2);
    }
}
