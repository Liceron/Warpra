//! Client-side rate limiting: [`RateLimiter`] and [`RateLimitedModel`].

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, NexuraError, ProviderCapabilities, Result,
    StreamDelta, Usage,
};
use parking_lot::Mutex;
use tokio::sync::Notify;
use tokio::time::Instant;

use crate::util::{open_stream, usage_tokens};

const WINDOW: Duration = Duration::from_secs(60);

/// Builder for [`RateLimiter`]. Every limit is optional; unset means unlimited.
#[derive(Debug, Clone, Default)]
pub struct RateLimiterBuilder {
    max_concurrent: Option<usize>,
    requests_per_minute: Option<usize>,
    tokens_per_minute: Option<u64>,
}

impl RateLimiterBuilder {
    /// At most this many calls (or open streams) at once.
    pub fn max_concurrent(mut self, n: usize) -> Self {
        self.max_concurrent = Some(n);
        self
    }

    /// At most this many call starts in any 60 second window.
    pub fn requests_per_minute(mut self, n: usize) -> Self {
        self.requests_per_minute = Some(n);
        self
    }

    /// Once reported usage reaches this many tokens in the last 60 seconds, new calls wait.
    pub fn tokens_per_minute(mut self, n: u64) -> Self {
        self.tokens_per_minute = Some(n);
        self
    }

    /// Validate (every limit must be at least 1) and build a shareable limiter.
    pub fn build(self) -> Result<Arc<RateLimiter>> {
        if self.max_concurrent == Some(0) || self.requests_per_minute == Some(0) || self.tokens_per_minute == Some(0) {
            return Err(NexuraError::validation("rate limits must be >= 1 (or unset)"));
        }
        Ok(Arc::new(RateLimiter {
            max_concurrent: self.max_concurrent,
            requests_per_minute: self.requests_per_minute,
            tokens_per_minute: self.tokens_per_minute,
            state: Mutex::new(State::default()),
            notify: Notify::new(),
        }))
    }
}

#[derive(Default)]
struct State {
    in_flight: usize,
    starts: VecDeque<Instant>,
    usage: VecDeque<(Instant, u64)>,
}

/// Paces model calls: a concurrency cap plus sliding-window requests-per-minute and
/// tokens-per-minute limits.
///
/// This follows the Python `RateLimiter`: a call starts only if fewer than `requests_per_minute`
/// calls started in the last 60 s, fewer than `tokens_per_minute` reported tokens were used in the
/// last 60 s and a concurrency slot is free; otherwise [`acquire`](Self::acquire) waits (on tokio
/// time, cancel-safe, never busy-looping). Token usage is only known after a call ends, so calls
/// already in flight can overshoot the token budget and calls that report no usage count as 0.
/// Share one limiter between several [`RateLimitedModel`]s to limit them together.
pub struct RateLimiter {
    max_concurrent: Option<usize>,
    requests_per_minute: Option<usize>,
    tokens_per_minute: Option<u64>,
    state: Mutex<State>,
    notify: Notify,
}

impl std::fmt::Debug for RateLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RateLimiter")
            .field("max_concurrent", &self.max_concurrent)
            .field("requests_per_minute", &self.requests_per_minute)
            .field("tokens_per_minute", &self.tokens_per_minute)
            .finish()
    }
}

impl RateLimiter {
    /// Start building a limiter.
    pub fn builder() -> RateLimiterBuilder {
        RateLimiterBuilder::default()
    }

    /// Calls currently holding a slot.
    pub fn in_flight(&self) -> usize {
        self.state.lock().in_flight
    }

    /// `None` if a slot was taken; `Some(ZERO)` to wait for a release; `Some(d)` to wait `d`.
    fn try_start(&self) -> Option<Duration> {
        let mut st = self.state.lock();
        if self.max_concurrent.is_some_and(|m| st.in_flight >= m) {
            return Some(Duration::ZERO);
        }
        let now = Instant::now();
        while st.starts.front().is_some_and(|t| now.duration_since(*t) >= WINDOW) {
            st.starts.pop_front();
        }
        while st.usage.front().is_some_and(|(t, _)| now.duration_since(*t) >= WINDOW) {
            st.usage.pop_front();
        }
        let mut delay = Duration::ZERO;
        if let Some(rpm) = self.requests_per_minute {
            if st.starts.len() >= rpm {
                let idx = st.starts.len() - rpm;
                delay = delay.max((st.starts[idx] + WINDOW).saturating_duration_since(now));
            }
        }
        if let Some(tpm) = self.tokens_per_minute {
            let mut used: u64 = st.usage.iter().map(|(_, t)| *t).sum();
            if used >= tpm {
                for (stamp, tokens) in &st.usage {
                    used -= tokens;
                    if used < tpm {
                        delay = delay.max((*stamp + WINDOW).saturating_duration_since(now));
                        break;
                    }
                }
            }
        }
        if delay > Duration::ZERO {
            return Some(delay);
        }
        st.in_flight += 1;
        st.starts.push_back(now);
        None
    }

    /// Wait until a call may start and take a slot. Dropping the future takes nothing.
    pub async fn acquire(self: &Arc<Self>) -> Permit {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.try_start() {
                None => return Permit { limiter: self.clone(), done: false },
                Some(d) if d.is_zero() => notified.await,
                Some(d) => {
                    tokio::select! {
                        _ = tokio::time::sleep(d) => {}
                        _ = &mut notified => {}
                    }
                }
            }
        }
    }

    fn release(&self, usage: Option<&Usage>) {
        {
            let mut st = self.state.lock();
            st.in_flight = st.in_flight.saturating_sub(1);
            let tokens = usage_tokens(usage);
            if tokens > 0 && self.tokens_per_minute.is_some() {
                st.usage.push_back((Instant::now(), tokens));
            }
        }
        self.notify.notify_waiters();
    }
}

/// A held concurrency slot. Releases on drop; use [`finish`](Self::finish) to also record usage.
#[must_use = "dropping a permit releases the slot immediately"]
pub struct Permit {
    limiter: Arc<RateLimiter>,
    done: bool,
}

impl Permit {
    /// Release the slot and count the call's reported tokens toward `tokens_per_minute`.
    pub fn finish(mut self, usage: Option<&Usage>) {
        self.done = true;
        self.limiter.release(usage);
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        if !self.done {
            self.limiter.release(None);
        }
    }
}

/// Wraps a model so every `generate` and `stream` call goes through a [`RateLimiter`].
///
/// A stream holds its slot until it ends, fails or is dropped. Place it inside
/// [`crate::RetryingModel`] so each retry waits for a slot again.
pub struct RateLimitedModel<M> {
    inner: M,
    limiter: Arc<RateLimiter>,
}

impl<M> RateLimitedModel<M> {
    /// Wrap `inner`.
    pub fn new(inner: M, limiter: Arc<RateLimiter>) -> Self {
        Self { inner, limiter }
    }

    /// The limiter in use.
    pub fn limiter(&self) -> &Arc<RateLimiter> {
        &self.limiter
    }

    async fn acquire(&self, ctx: &ExecutionContext) -> Result<Permit> {
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(NexuraError::Cancelled),
            p = self.limiter.acquire() => Ok(p),
        }
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for RateLimitedModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        let permit = self.acquire(ctx).await?;
        let r = self.inner.generate(request, ctx).await;
        permit.finish(r.as_ref().ok().and_then(|r| r.usage.as_ref()));
        r
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let permit = self.acquire(ctx).await?;
        let mut inner = open_stream(&self.inner, request, ctx).await?; // permit drops (releases) on error
        Ok(Box::pin(async_stream::try_stream! {
            let mut usage: Option<Usage> = None;
            while let Some(item) = inner.next().await {
                match item {
                    Ok(d) => {
                        if let StreamDelta::Usage { usage: u } = &d {
                            usage = Some(u.clone());
                        }
                        yield d;
                    }
                    Err(e) => {
                        permit.finish(usage.as_ref());
                        Err(e)?;
                        unreachable!();
                    }
                }
            }
            permit.finish(usage.as_ref());
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use nexura_core::{collect_stream, Message};

    fn req() -> GenerationRequest {
        GenerationRequest::new(vec![Message::user("hi")])
    }

    #[test]
    fn zero_limits_rejected() {
        assert!(RateLimiter::builder().requests_per_minute(0).build().is_err());
        assert!(RateLimiter::builder().max_concurrent(0).build().is_err());
        assert!(RateLimiter::builder().tokens_per_minute(0).build().is_err());
        assert!(RateLimiter::builder().build().is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn requests_per_minute_waits_for_window() {
        let lim = RateLimiter::builder().requests_per_minute(2).build().unwrap();
        let m = RateLimitedModel::new(FakeChatModel::always("ok"), lim);
        let ctx = ExecutionContext::new();
        let start = Instant::now();
        m.generate(req(), &ctx).await.unwrap();
        tokio::time::sleep(Duration::from_secs(10)).await;
        m.generate(req(), &ctx).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(10), "within limit: no wait");
        m.generate(req(), &ctx).await.unwrap(); // third must wait until first start ages out (t=60)
        assert_eq!(start.elapsed(), Duration::from_secs(60));
        m.generate(req(), &ctx).await.unwrap(); // fourth waits for the second start (t=70)
        assert_eq!(start.elapsed(), Duration::from_secs(70));
    }

    #[tokio::test(start_paused = true)]
    async fn tokens_per_minute_waits_until_usage_ages_out() {
        let lim = RateLimiter::builder().tokens_per_minute(100).build().unwrap();
        let fake = FakeChatModel::new([Response::text("a").with_tokens(60, 60), Response::text("b").with_tokens(1, 1)]);
        let m = RateLimitedModel::new(fake, lim);
        let ctx = ExecutionContext::new();
        let start = Instant::now();
        m.generate(req(), &ctx).await.unwrap(); // reports 120 tokens >= 100
        assert_eq!(start.elapsed(), Duration::ZERO);
        m.generate(req(), &ctx).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(60));
    }

    #[tokio::test(start_paused = true)]
    async fn concurrency_cap_serialises_calls() {
        let lim = RateLimiter::builder().max_concurrent(1).build().unwrap();
        let fake = Arc::new(FakeChatModel::new([
            Response::text("a").with_delay(Duration::from_secs(5)),
            Response::text("b").with_delay(Duration::from_secs(5)),
        ]));
        let m = Arc::new(RateLimitedModel::new(fake, lim.clone()));
        let start = Instant::now();
        let ctx = ExecutionContext::new();
        let (m1, m2, c1, c2) = (m.clone(), m.clone(), ctx.clone(), ctx.clone());
        let t1 = tokio::spawn(async move { m1.generate(req(), &c1).await.unwrap() });
        let t2 = tokio::spawn(async move { m2.generate(req(), &c2).await.unwrap() });
        t1.await.unwrap();
        t2.await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(10));
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn slot_released_on_error() {
        let lim = RateLimiter::builder().max_concurrent(1).build().unwrap();
        let m = RateLimitedModel::new(FakeChatModel::new(vec![Response::server_error(500), Response::text("ok")]), lim.clone());
        let ctx = ExecutionContext::new();
        assert!(m.generate(req(), &ctx).await.is_err());
        assert_eq!(lim.in_flight(), 0);
        assert!(m.generate(req(), &ctx).await.is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_wait_takes_nothing() {
        let lim = RateLimiter::builder().max_concurrent(1).build().unwrap();
        let held = lim.acquire().await;
        let m = RateLimitedModel::new(FakeChatModel::always("ok"), lim.clone());
        let ctx = ExecutionContext::new();
        let c = ctx.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            c.cancel();
        });
        assert!(matches!(m.generate(req(), &ctx).await, Err(NexuraError::Cancelled)));
        assert_eq!(lim.in_flight(), 1);
        drop(held);
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_holds_slot_until_consumed_or_dropped() {
        let lim = RateLimiter::builder().max_concurrent(1).build().unwrap();
        let m = RateLimitedModel::new(FakeChatModel::new(["streamed text here"]).with_chunk_size(4), lim.clone());
        let ctx = ExecutionContext::new();
        let s = m.stream(req(), &ctx).await.unwrap();
        assert_eq!(lim.in_flight(), 1);
        assert_eq!(collect_stream(s).await.unwrap().message.text(), "streamed text here");
        assert_eq!(lim.in_flight(), 0);

        let m = RateLimitedModel::new(FakeChatModel::new(["streamed text here"]).with_chunk_size(4), lim.clone());
        let s = m.stream(req(), &ctx).await.unwrap();
        assert_eq!(lim.in_flight(), 1);
        drop(s);
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_usage_counts_toward_tokens_per_minute() {
        let lim = RateLimiter::builder().tokens_per_minute(10).build().unwrap();
        let fake = FakeChatModel::new([Response::text("hello world").with_tokens(20, 20), Response::text("x")]);
        let m = RateLimitedModel::new(fake, lim);
        let ctx = ExecutionContext::new();
        let s = m.stream(req(), &ctx).await.unwrap();
        collect_stream(s).await.unwrap();
        let start = Instant::now();
        m.generate(req(), &ctx).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(60));
    }

    #[tokio::test(start_paused = true)]
    async fn limiter_is_shared_between_models() {
        let lim = RateLimiter::builder().requests_per_minute(1).build().unwrap();
        let a = RateLimitedModel::new(FakeChatModel::always("a"), lim.clone());
        let b = RateLimitedModel::new(FakeChatModel::always("b"), lim);
        let ctx = ExecutionContext::new();
        let start = Instant::now();
        a.generate(req(), &ctx).await.unwrap();
        b.generate(req(), &ctx).await.unwrap();
        assert_eq!(start.elapsed(), Duration::from_secs(60));
    }
}
