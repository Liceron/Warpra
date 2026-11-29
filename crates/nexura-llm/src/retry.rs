//! [`RetryingModel`]: exponential backoff with jitter for transient provider failures.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{
    BoxDeltaStream, ChatModel, EmbedPurpose, EmbeddingModel, EmbeddingResult, ExecutionContext, GenerationRequest, ModelResponse,
    NexuraError, ProviderCapabilities, Result,
};
use rand::Rng;

use crate::util::{cancellable_sleep, open_stream};

/// How the computed backoff delay is randomised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Jitter {
    /// Exact exponential delays (deterministic; handy in tests).
    None,
    /// Multiply by a uniform factor in `[0.5, 1.0]` (the Python SDK's behaviour).
    #[default]
    Equal,
    /// Multiply by a uniform factor in `[0.0, 1.0]`.
    Full,
}

/// Decides whether, and how long to wait before, another attempt is made.
///
/// Defaults mirror the Python `RetryModel`: 3 attempts, 0.5 s base delay doubling up to 8 s, equal
/// jitter, and only [`NexuraError::is_retryable`] errors are retried (so authentication errors,
/// 4xx rejections and exhausted quotas never are).
#[derive(Clone)]
pub struct RetryPolicy {
    max_attempts: u32,
    base_delay: Duration,
    max_delay: Duration,
    jitter: Jitter,
    predicate: Arc<dyn Fn(&NexuraError) -> bool + Send + Sync>,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            jitter: Jitter::Equal,
            predicate: Arc::new(NexuraError::is_retryable),
        }
    }
}

impl std::fmt::Debug for RetryPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryPolicy")
            .field("max_attempts", &self.max_attempts)
            .field("base_delay", &self.base_delay)
            .field("max_delay", &self.max_delay)
            .field("jitter", &self.jitter)
            .finish_non_exhaustive()
    }
}

impl RetryPolicy {
    /// The default policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// Total attempts including the first (minimum 1).
    pub fn max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n.max(1);
        self
    }

    /// Delay before the second attempt; doubles for each further one.
    pub fn base_delay(mut self, d: Duration) -> Self {
        self.base_delay = d;
        self
    }

    /// Upper bound for every wait, including a server-provided `retry_after`.
    pub fn max_delay(mut self, d: Duration) -> Self {
        self.max_delay = d;
        self
    }

    /// Choose the jitter mode.
    pub fn jitter(mut self, j: Jitter) -> Self {
        self.jitter = j;
        self
    }

    /// Replace the "is this error worth retrying" predicate.
    pub fn retry_if(mut self, f: impl Fn(&NexuraError) -> bool + Send + Sync + 'static) -> Self {
        self.predicate = Arc::new(f);
        self
    }

    /// Configured attempt limit.
    pub fn attempts(&self) -> u32 {
        self.max_attempts
    }

    /// Whether `err` is eligible for a retry under this policy.
    pub fn should_retry(&self, err: &NexuraError) -> bool {
        (self.predicate)(err)
    }

    /// Wait before attempt `attempt + 1`, where `attempt` counts from 1.
    ///
    /// A `retry_after` carried by the error is honoured (capped at `max_delay`, no jitter);
    /// otherwise `min(max_delay, base * 2^(attempt-1))` with jitter applied.
    pub fn delay_for(&self, attempt: u32, err: &NexuraError) -> Duration {
        if let Some(ra) = err.retry_after() {
            return ra.min(self.max_delay);
        }
        let exp = attempt.saturating_sub(1).min(32);
        let backoff = self.base_delay.saturating_mul(1u32 << exp.min(31)).min(self.max_delay);
        let factor = match self.jitter {
            Jitter::None => 1.0,
            Jitter::Equal => rand::thread_rng().gen_range(0.5..=1.0),
            Jitter::Full => rand::thread_rng().gen_range(0.0..=1.0),
        };
        backoff.mul_f64(factor)
    }
}

async fn run_with_retry<T, F, Fut>(policy: &RetryPolicy, ctx: &ExecutionContext, counter: &AtomicU64, mut op: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut attempt = 1u32;
    loop {
        ctx.check_cancelled()?;
        counter.fetch_add(1, Ordering::Relaxed);
        match op().await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if attempt >= policy.max_attempts || !policy.should_retry(&e) {
                    return Err(e);
                }
                let delay = policy.delay_for(attempt, &e);
                tracing::debug!(attempt, code = e.code(), ?delay, "retrying model call");
                cancellable_sleep(delay, ctx).await?;
                attempt += 1;
            }
        }
    }
}

/// Retries transient failures of the wrapped chat model.
///
/// `stream` retries only failures that happen before the first delta is delivered (including a
/// failing `stream()` call): once the caller holds partial output a retry would repeat it, so a later
/// failure is passed through unchanged. Waits are cancellable through the [`ExecutionContext`].
pub struct RetryingModel<M> {
    inner: M,
    policy: RetryPolicy,
    attempts: AtomicU64,
}

impl<M> RetryingModel<M> {
    /// Wrap `inner` with `policy`.
    pub fn new(inner: M, policy: RetryPolicy) -> Self {
        Self { inner, policy, attempts: AtomicU64::new(0) }
    }

    /// Total attempts made so far across all calls.
    pub fn attempts_made(&self) -> u64 {
        self.attempts.load(Ordering::Relaxed)
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// The retry policy.
    pub fn policy(&self) -> &RetryPolicy {
        &self.policy
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for RetryingModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        run_with_retry(&self.policy, ctx, &self.attempts, || self.inner.generate(request.clone(), ctx)).await
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        run_with_retry(&self.policy, ctx, &self.attempts, || open_stream(&self.inner, request.clone(), ctx)).await
    }
}

/// Retries transient failures of the wrapped embedding model.
pub struct RetryingEmbeddings<E> {
    inner: E,
    policy: RetryPolicy,
    attempts: AtomicU64,
}

impl<E> RetryingEmbeddings<E> {
    /// Wrap `inner` with `policy`.
    pub fn new(inner: E, policy: RetryPolicy) -> Self {
        Self { inner, policy, attempts: AtomicU64::new(0) }
    }

    /// Total attempts made so far.
    pub fn attempts_made(&self) -> u64 {
        self.attempts.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl<E: EmbeddingModel> EmbeddingModel for RetryingEmbeddings<E> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn dimensions(&self) -> Option<usize> {
        self.inner.dimensions()
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        run_with_retry(&self.policy, ctx, &self.attempts, || self.inner.embed(texts, purpose, ctx)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use futures::StreamExt;
    use nexura_core::{collect_stream, Message};
    use tokio::time::Instant;

    fn req() -> GenerationRequest {
        GenerationRequest::new(vec![Message::user("hi")])
    }

    fn policy() -> RetryPolicy {
        RetryPolicy::new().jitter(Jitter::None)
    }

    #[tokio::test(start_paused = true)]
    async fn retries_with_exponential_backoff() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(503), Response::server_error(500), Response::text("ok")]));
        let m = RetryingModel::new(fake.clone(), policy());
        let start = Instant::now();
        let r = m.generate(req(), &ExecutionContext::new()).await.unwrap();
        assert_eq!(r.message.text(), "ok");
        assert_eq!(fake.call_count(), 3);
        assert_eq!(m.attempts_made(), 3);
        // 500ms before attempt 2, 1000ms before attempt 3.
        assert_eq!(start.elapsed(), Duration::from_millis(1500));
    }

    #[tokio::test(start_paused = true)]
    async fn gives_up_after_max_attempts_with_last_error() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(500), Response::server_error(502), Response::server_error(503), Response::text("never")]));
        let m = RetryingModel::new(fake.clone(), policy().max_attempts(3));
        let e = m.generate(req(), &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { status: 503, .. }));
        assert_eq!(fake.call_count(), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn non_retryable_errors_fail_immediately() {
        for resp in [Response::auth_error(), Response::client_error(400), Response::quota_exceeded(), Response::context_length()] {
            let fake = Arc::new(FakeChatModel::new(vec![resp, Response::text("never")]));
            let m = RetryingModel::new(fake.clone(), policy());
            assert!(m.generate(req(), &ExecutionContext::new()).await.is_err());
            assert_eq!(fake.call_count(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn respects_retry_after_and_caps_it() {
        let fake = Arc::new(FakeChatModel::new(vec![
            Response::rate_limited(Some(Duration::from_secs(3))),
            Response::rate_limited(Some(Duration::from_secs(120))),
            Response::text("ok"),
        ]));
        let m = RetryingModel::new(fake, policy().max_delay(Duration::from_secs(10)));
        let start = Instant::now();
        m.generate(req(), &ExecutionContext::new()).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(13));
    }

    #[tokio::test(start_paused = true)]
    async fn backoff_is_capped_by_max_delay() {
        let p = policy().base_delay(Duration::from_secs(1)).max_delay(Duration::from_secs(5));
        let e = NexuraError::Http("x".into());
        let d: Vec<_> = (1..=6).map(|a| p.delay_for(a, &e).as_secs()).collect();
        assert_eq!(d, vec![1, 2, 4, 5, 5, 5]);
        assert_eq!(p.delay_for(200, &e), Duration::from_secs(5));
    }

    #[test]
    fn jitter_stays_in_bounds() {
        let e = NexuraError::Http("x".into());
        let eq = RetryPolicy::new().base_delay(Duration::from_secs(4)).jitter(Jitter::Equal);
        let full = RetryPolicy::new().base_delay(Duration::from_secs(4)).jitter(Jitter::Full);
        for _ in 0..200 {
            let d = eq.delay_for(1, &e);
            assert!(d >= Duration::from_secs(2) && d <= Duration::from_secs(4), "{d:?}");
            assert!(full.delay_for(1, &e) <= Duration::from_secs(4));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn custom_predicate_can_widen_or_narrow() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::client_error(409), Response::text("ok")]));
        let m = RetryingModel::new(fake.clone(), policy().retry_if(|e| matches!(e, NexuraError::ProviderClient { status: 409, .. })));
        assert_eq!(m.generate(req(), &ExecutionContext::new()).await.unwrap().message.text(), "ok");
        assert_eq!(fake.call_count(), 2);

        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(500), Response::text("ok")]));
        let m = RetryingModel::new(fake.clone(), policy().retry_if(|_| false));
        assert!(m.generate(req(), &ExecutionContext::new()).await.is_err());
        assert_eq!(fake.call_count(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_interrupts_backoff() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(500), Response::text("ok")]));
        let m = RetryingModel::new(fake.clone(), policy().base_delay(Duration::from_secs(30)));
        let ctx = ExecutionContext::new();
        let c = ctx.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            c.cancel();
        });
        let e = m.generate(req(), &ctx).await.unwrap_err();
        assert!(matches!(e, NexuraError::Cancelled));
        assert_eq!(fake.call_count(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_retries_before_first_delta() {
        let fake = Arc::new(FakeChatModel::new(vec![Response::server_error(503), Response::text("hello there")]).with_chunk_size(4));
        let m = RetryingModel::new(fake.clone(), policy());
        let s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        assert_eq!(collect_stream(s).await.unwrap().message.text(), "hello there");
        assert_eq!(fake.call_count(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_never_retries_after_content() {
        let fake = Arc::new(
            FakeChatModel::new(vec![
                Response::partial_then_error("abcdefgh", || NexuraError::ProviderServer { provider: "f".into(), status: 500, message: "mid".into() }),
                Response::text("second"),
            ])
            .with_chunk_size(4),
        );
        let m = RetryingModel::new(fake.clone(), policy());
        let mut s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        let mut texts = 0;
        let mut err = None;
        while let Some(d) = s.next().await {
            match d {
                Ok(_) => texts += 1,
                Err(e) => err = Some(e),
            }
        }
        assert_eq!(texts, 2);
        assert!(matches!(err, Some(NexuraError::ProviderServer { .. })));
        assert_eq!(fake.call_count(), 1, "no retry once content was yielded");
    }

    #[tokio::test(start_paused = true)]
    async fn embeddings_retry() {
        use crate::fake::FakeEmbeddings;
        struct Flaky(FakeEmbeddings, parking_lot::Mutex<u32>);
        #[async_trait]
        impl EmbeddingModel for Flaky {
            fn model_id(&self) -> &str {
                "flaky"
            }
            async fn embed(&self, t: &[String], p: EmbedPurpose, c: &ExecutionContext) -> Result<EmbeddingResult> {
                let n = {
                    let mut g = self.1.lock();
                    *g += 1;
                    *g
                };
                if n < 3 {
                    return Err(NexuraError::Http("reset".into()));
                }
                self.0.embed(t, p, c).await
            }
        }
        let m = RetryingEmbeddings::new(Flaky(FakeEmbeddings::new(8), Default::default()), policy());
        let v = m.embed_query("hello", &ExecutionContext::new()).await.unwrap();
        assert_eq!(v.len(), 8);
        assert_eq!(m.attempts_made(), 3);
    }
}
