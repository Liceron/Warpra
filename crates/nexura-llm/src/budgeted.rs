//! [`BudgetedModel`] and [`BudgetedEmbeddings`]: admit before dispatch, settle after, exactly as the
//! Python provider base class does around `generate` / `stream` / `embed`.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::{
    BoxDeltaStream, Budget, ChatModel, EmbedPurpose, EmbeddingModel, EmbeddingResult, ExecutionContext, GenerationRequest,
    ModelResponse, NexuraError, ProviderCapabilities, ReservationId, Result, StreamDelta, Usage,
};

/// A granted reservation that settles itself as failed if it is dropped unsettled (the caller
/// dropped the future or the stream), using the latest usage seen.
struct Held {
    budget: Arc<dyn Budget>,
    id: Option<ReservationId>,
    model_id: String,
    usage: Option<Usage>,
}

impl Held {
    async fn admit(budget: Arc<dyn Budget>, model_id: &str, estimate: u64, operation: &str) -> Result<Self> {
        let id = budget.admit(model_id, estimate, operation).await?;
        Ok(Self { budget, id: Some(id), model_id: model_id.to_string(), usage: None })
    }

    async fn settle(&mut self, usage: Option<&Usage>, failed: bool) -> Result<()> {
        match self.id.take() {
            Some(id) => self.budget.settle(id, &self.model_id, usage, failed).await,
            None => Ok(()),
        }
    }

    /// Settle after an error: the call's own error is what the caller needs, so a settle failure is
    /// only logged.
    async fn settle_failed(&mut self, usage: Option<&Usage>) {
        if let Err(e) = self.settle(usage, true).await {
            tracing::warn!(model = %self.model_id, error = %e, "budget settlement after failure failed");
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let (budget, model_id, usage) = (self.budget.clone(), self.model_id.clone(), self.usage.take());
            match tokio::runtime::Handle::try_current() {
                Ok(h) => {
                    h.spawn(async move {
                        if let Err(e) = budget.settle(id, &model_id, usage.as_ref(), true).await {
                            tracing::warn!(model = %model_id, error = %e, "budget settlement of dropped call failed");
                        }
                    });
                }
                Err(_) => tracing::warn!(model = %model_id, "no runtime to settle a dropped call's budget reservation"),
            }
        }
    }
}

fn cancelled(what: &str, model_id: &str) -> NexuraError {
    NexuraError::StreamCancelled(format!("{what} cancelled for provider '{model_id}'"))
}

/// Enforces the [`ExecutionContext`]'s budget around every call of the wrapped model.
///
/// When `ctx.budget` is set, each call first `admit`s `request.estimate_tokens()` (a refusal such as
/// `BudgetExceeded` is returned before anything is sent) and afterwards `settle`s with the reported
/// usage. Failure handling mirrors Python's `BaseProvider`:
///
/// * `generate`: success settles `failed = false` with the response usage; any error or cancellation
///   settles `failed = true` with no usage; a dropped future settles `failed = true` in the background.
/// * `stream`: the latest `Usage` delta is tracked; a clean end settles `failed = false`; an error,
///   cancellation or a stream dropped before its end settles `failed = true` with that latest usage.
/// * a context cancelled before the call starts fails with `StreamCancelled` without admitting.
///
/// Without a budget in the context the call passes through untouched. Wrap *inside* a
/// [`crate::RetryingModel`] so every attempt is admitted and settled separately, and *outside* a
/// [`crate::TimeoutModel`] so timeouts settle as failures.
pub struct BudgetedModel<M> {
    inner: M,
}

impl<M> BudgetedModel<M> {
    /// Wrap `inner`.
    pub fn new(inner: M) -> Self {
        Self { inner }
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.inner
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for BudgetedModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        let id = self.inner.model_id();
        if ctx.is_cancelled() {
            return Err(cancelled("generation", id));
        }
        let Some(budget) = ctx.budget.clone() else {
            return self.inner.generate(request, ctx).await;
        };
        let mut held = Held::admit(budget, id, request.estimate_tokens(), "generate").await?;
        let result = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(cancelled("generation", id)),
            r = self.inner.generate(request, ctx) => r,
        };
        match result {
            Ok(resp) => {
                held.settle(resp.usage.as_ref(), false).await?;
                Ok(resp)
            }
            Err(e) => {
                held.settle_failed(None).await;
                Err(e)
            }
        }
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let id = self.inner.model_id().to_string();
        if ctx.is_cancelled() {
            return Err(cancelled("streaming", &id));
        }
        let Some(budget) = ctx.budget.clone() else {
            return self.inner.stream(request, ctx).await;
        };
        let mut held = Held::admit(budget, &id, request.estimate_tokens(), "stream").await?;
        let mut inner = match self.inner.stream(request, ctx).await {
            Ok(s) => s,
            Err(e) => {
                held.settle_failed(None).await;
                return Err(e);
            }
        };
        let ctx = ctx.clone();
        Ok(Box::pin(async_stream::try_stream! {
            loop {
                let next = tokio::select! {
                    biased;
                    _ = ctx.cancel.cancelled() => Err(()),
                    n = inner.next() => Ok(n),
                };
                match next {
                    Err(()) => {
                        let u = held.usage.clone();
                        held.settle_failed(u.as_ref()).await;
                        Err(cancelled("streaming", &id))?;
                    }
                    Ok(None) => break,
                    Ok(Some(Err(e))) => {
                        let u = held.usage.clone();
                        held.settle_failed(u.as_ref()).await;
                        Err(e)?;
                    }
                    Ok(Some(Ok(d))) => {
                        if let StreamDelta::Usage { usage } = &d {
                            held.usage = Some(usage.clone());
                        }
                        yield d;
                    }
                }
            }
            let u = held.usage.clone();
            held.settle(u.as_ref(), false).await?;
        }))
    }
}

/// Conservative token estimate for embedding admission: UTF-8 bytes of all texts, at least 64.
pub fn estimate_embed_tokens(texts: &[String]) -> u64 {
    texts.iter().map(|t| t.len() as u64).sum::<u64>().max(64)
}

/// Budget enforcement around an embedding model (operation `embed`, settled with the result usage).
pub struct BudgetedEmbeddings<E> {
    inner: E,
}

impl<E> BudgetedEmbeddings<E> {
    /// Wrap `inner`.
    pub fn new(inner: E) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl<E: EmbeddingModel> EmbeddingModel for BudgetedEmbeddings<E> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn dimensions(&self) -> Option<usize> {
        self.inner.dimensions()
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        let id = self.inner.model_id();
        if ctx.is_cancelled() {
            return Err(cancelled("embedding", id));
        }
        let Some(budget) = ctx.budget.clone() else {
            return self.inner.embed(texts, purpose, ctx).await;
        };
        let mut held = Held::admit(budget, id, estimate_embed_tokens(texts), "embed").await?;
        let result = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(cancelled("embedding", id)),
            r = self.inner.embed(texts, purpose, ctx) => r,
        };
        match result {
            Ok(r) => {
                held.settle(r.usage.as_ref(), false).await?;
                Ok(r)
            }
            Err(e) => {
                held.settle_failed(None).await;
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{BudgetLimits, SharedBudget};
    use crate::fake::{FakeChatModel, FakeEmbeddings, Response};
    use crate::retry::{Jitter, RetryPolicy, RetryingModel};
    use crate::timeout::TimeoutModel;
    use nexura_core::{collect_stream, Message};
    use parking_lot::Mutex;
    use std::time::Duration;

    const M: &str = "mock-model";

    fn req(text: &str) -> GenerationRequest {
        GenerationRequest::new(vec![Message::user(text)])
    }

    fn ctx_with(budget: Arc<dyn Budget>) -> ExecutionContext {
        ExecutionContext::new().with_budget(budget)
    }

    #[derive(Debug, Clone, PartialEq)]
    enum Event {
        Admit { model: String, tokens: u64, op: String },
        Settle { model: String, usage: Option<Usage>, failed: bool },
    }

    /// Records the exact calls made on the `Budget` trait and always grants.
    #[derive(Default)]
    struct Recorder {
        events: Mutex<Vec<Event>>,
        refuse: bool,
    }

    #[async_trait]
    impl Budget for Recorder {
        async fn admit(&self, model_id: &str, estimated_tokens: u64, operation: &str) -> Result<ReservationId> {
            self.events.lock().push(Event::Admit { model: model_id.into(), tokens: estimated_tokens, op: operation.into() });
            if self.refuse {
                return Err(NexuraError::BudgetExceeded("recorder refuses".into()));
            }
            Ok(ReservationId(format!("r{}", self.events.lock().len())))
        }
        async fn settle(&self, _r: ReservationId, model_id: &str, usage: Option<&Usage>, failed: bool) -> Result<()> {
            self.events.lock().push(Event::Settle { model: model_id.into(), usage: usage.cloned(), failed });
            Ok(())
        }
    }

    #[tokio::test]
    async fn without_budget_passes_through() {
        let m = BudgetedModel::new(FakeChatModel::new(["ok"]));
        assert_eq!(m.generate(req("x"), &ExecutionContext::new()).await.unwrap().message.text(), "ok");
    }

    #[tokio::test]
    async fn generate_admits_estimate_then_settles_with_usage() {
        let rec = Arc::new(Recorder::default());
        let fake = FakeChatModel::new([Response::text("ok").with_tokens(12, 3)]).with_model_id(M);
        let m = BudgetedModel::new(fake);
        let r = req("hello");
        let est = r.estimate_tokens();
        m.generate(r, &ctx_with(rec.clone())).await.unwrap();
        assert_eq!(
            *rec.events.lock(),
            vec![
                Event::Admit { model: M.into(), tokens: est, op: "generate".into() },
                Event::Settle { model: M.into(), usage: Some(Usage::new(12, 3)), failed: false },
            ]
        );
    }

    #[tokio::test]
    async fn refusal_stops_before_dispatch() {
        let rec = Arc::new(Recorder { refuse: true, ..Default::default() });
        let fake = Arc::new(FakeChatModel::new(["never"]));
        let m = BudgetedModel::new(fake.clone());
        let e = m.generate(req("x"), &ctx_with(rec.clone())).await.unwrap_err();
        assert!(matches!(e, NexuraError::BudgetExceeded(_)));
        assert_eq!(fake.call_count(), 0);
        assert_eq!(rec.events.lock().len(), 1, "no settle for a refused admission");
        assert!(m.stream(req("x"), &ctx_with(rec)).await.is_err());
        assert_eq!(fake.call_count(), 0);
    }

    #[tokio::test]
    async fn error_settles_failed_and_releases_real_budget() {
        let budget = SharedBudget::with_limits(BudgetLimits::tokens(100_000)).unwrap();
        let fake = FakeChatModel::new(vec![Response::server_error(500)]).with_model_id(M);
        let m = BudgetedModel::new(fake);
        let e = m.generate(req("x"), &ctx_with(budget.clone())).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { .. }));
        let s = budget.status();
        assert_eq!((s.reserved_tokens, s.committed_tokens), (0, 0));
        assert_eq!(budget.open_reservations(), 0);
    }

    #[tokio::test]
    async fn real_budget_refuses_second_call_until_first_settles_small() {
        let r = req("hi");
        let est = r.estimate_tokens();
        let budget = SharedBudget::with_limits(BudgetLimits::tokens(est + est / 2)).unwrap();
        let fake = Arc::new(FakeChatModel::new([Response::text("a").with_tokens(5, 5), Response::text("b").with_tokens(5, 5)]).with_model_id(M));
        let m = Arc::new(BudgetedModel::new(fake.clone()));
        let ctx = ctx_with(budget.clone());
        m.generate(r.clone(), &ctx).await.unwrap();
        // The first call settled at 10 tokens, so a second fits again.
        m.generate(r, &ctx).await.unwrap();
        assert_eq!(budget.status().committed_tokens, 20);
        // Concurrent calls: only one reservation fits at a time.
        let fake2 = Arc::new(FakeChatModel::new([Response::text("c").with_delay(Duration::from_millis(50)), Response::text("d")]).with_model_id(M));
        let m2 = Arc::new(BudgetedModel::new(fake2.clone()));
        let (m2a, c2) = (m2.clone(), ctx.clone());
        let t = tokio::spawn(async move { m2a.generate(req("hi"), &c2).await });
        tokio::task::yield_now().await;
        let e = m2.generate(req("hi"), &ctx).await.unwrap_err();
        assert!(matches!(e, NexuraError::BudgetExceeded(_)));
        t.await.unwrap().unwrap();
        assert_eq!(fake2.call_count(), 1);
    }

    #[tokio::test]
    async fn timeout_inside_settles_as_failure() {
        tokio::time::pause();
        let rec = Arc::new(Recorder::default());
        let slow = FakeChatModel::new([Response::text("late").with_delay(Duration::from_secs(60))]).with_model_id(M);
        let m = BudgetedModel::new(TimeoutModel::new(slow, Duration::from_secs(1)));
        let e = m.generate(req("x"), &ctx_with(rec.clone())).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderTimeout { .. }));
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, usage: None, .. })));
    }

    #[tokio::test]
    async fn cancelled_before_start_does_not_admit() {
        let rec = Arc::new(Recorder::default());
        let ctx = ctx_with(rec.clone());
        ctx.cancel.cancel();
        let m = BudgetedModel::new(FakeChatModel::new(["x"]));
        assert!(matches!(m.generate(req("x"), &ctx).await, Err(NexuraError::StreamCancelled(_))));
        assert!(matches!(m.stream(req("x"), &ctx).await, Err(NexuraError::StreamCancelled(_))));
        assert!(rec.events.lock().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn cancel_during_generate_settles_failed() {
        let rec = Arc::new(Recorder::default());
        let ctx = ctx_with(rec.clone());
        let c = ctx.cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            c.cancel();
        });
        let m = BudgetedModel::new(FakeChatModel::new([Response::text("x").with_delay(Duration::from_secs(30))]).with_model_id(M));
        let e = m.generate(req("x"), &ctx).await.unwrap_err();
        assert!(matches!(e, NexuraError::StreamCancelled(_)));
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, .. })));
    }

    #[tokio::test]
    async fn dropped_generate_future_settles_in_background() {
        tokio::time::pause();
        let rec = Arc::new(Recorder::default());
        let m = BudgetedModel::new(FakeChatModel::new([Response::text("x").with_delay(Duration::from_secs(30))]).with_model_id(M));
        let ctx = ctx_with(rec.clone());
        {
            let fut = m.generate(req("x"), &ctx);
            let _ = tokio::time::timeout(Duration::from_secs(1), fut).await; // drops the future mid-call
        }
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, .. })), "{:?}", rec.events.lock());
    }

    #[tokio::test]
    async fn stream_settles_with_latest_usage_on_clean_end() {
        let rec = Arc::new(Recorder::default());
        let fake = FakeChatModel::new([Response::text("streamed answer").with_tokens(20, 6)]).with_model_id(M).with_chunk_size(5);
        let m = BudgetedModel::new(fake);
        let r = req("x");
        let est = r.estimate_tokens();
        let s = m.stream(r, &ctx_with(rec.clone())).await.unwrap();
        assert_eq!(rec.events.lock().len(), 1, "admitted when the stream opens, not settled yet");
        let resp = collect_stream(s).await.unwrap();
        assert_eq!(resp.message.text(), "streamed answer");
        assert_eq!(
            *rec.events.lock(),
            vec![
                Event::Admit { model: M.into(), tokens: est, op: "stream".into() },
                Event::Settle { model: M.into(), usage: Some(Usage::new(20, 6)), failed: false },
            ]
        );
    }

    #[tokio::test]
    async fn stream_error_settles_failed_with_latest_usage() {
        let rec = Arc::new(Recorder::default());
        let fake = FakeChatModel::new([Response::partial_then_error("abcdefgh", || NexuraError::Http("cut".into()))]).with_model_id(M).with_chunk_size(4);
        let m = BudgetedModel::new(fake);
        let s = m.stream(req("x"), &ctx_with(rec.clone())).await.unwrap();
        assert!(collect_stream(s).await.is_err());
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, usage: None, .. })));
    }

    #[tokio::test]
    async fn stream_open_failure_settles_failed() {
        let rec = Arc::new(Recorder::default());
        let m = BudgetedModel::new(FakeChatModel::new(vec![Response::server_error(503)]).with_model_id(M));
        assert!(m.stream(req("x"), &ctx_with(rec.clone())).await.is_err());
        assert_eq!(rec.events.lock().len(), 2);
        assert!(matches!(rec.events.lock()[1], Event::Settle { failed: true, .. }));
    }

    #[tokio::test]
    async fn stream_cancel_mid_stream_settles_failed_with_usage_seen() {
        let rec = Arc::new(Recorder::default());
        let fake = FakeChatModel::new([Response::text("0123456789").with_tokens(3, 4)]).with_model_id(M).with_chunk_size(2);
        let m = BudgetedModel::new(fake);
        let ctx = ctx_with(rec.clone());
        let mut s = m.stream(req("x"), &ctx).await.unwrap();
        s.next().await.unwrap().unwrap();
        ctx.cancel.cancel();
        let e = s.next().await.unwrap().unwrap_err();
        assert!(matches!(e, NexuraError::StreamCancelled(_)));
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, .. })));
    }

    #[tokio::test]
    async fn dropped_stream_settles_failed_in_background() {
        let rec = Arc::new(Recorder::default());
        let m = BudgetedModel::new(FakeChatModel::new([Response::text("0123456789")]).with_model_id(M).with_chunk_size(2));
        let mut s = m.stream(req("x"), &ctx_with(rec.clone())).await.unwrap();
        s.next().await.unwrap().unwrap();
        drop(s);
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
        assert!(matches!(rec.events.lock().last(), Some(Event::Settle { failed: true, .. })));
    }

    #[tokio::test(start_paused = true)]
    async fn every_retry_attempt_is_admitted_and_settled() {
        let rec = Arc::new(Recorder::default());
        let fake = FakeChatModel::new(vec![Response::server_error(500), Response::server_error(500), Response::text("ok").with_tokens(1, 1)]).with_model_id(M);
        let m = RetryingModel::new(BudgetedModel::new(fake), RetryPolicy::new().jitter(Jitter::None));
        m.generate(req("x"), &ctx_with(rec.clone())).await.unwrap();
        let ev = rec.events.lock();
        let admits = ev.iter().filter(|e| matches!(e, Event::Admit { .. })).count();
        let failed = ev.iter().filter(|e| matches!(e, Event::Settle { failed: true, .. })).count();
        let ok = ev.iter().filter(|e| matches!(e, Event::Settle { failed: false, .. })).count();
        assert_eq!((admits, failed, ok), (3, 2, 1));
    }

    #[tokio::test]
    async fn embeddings_admit_and_settle() {
        let rec = Arc::new(Recorder::default());
        let m = BudgetedEmbeddings::new(FakeEmbeddings::new(8).with_model_id("emb"));
        let texts = vec!["hello world".to_string()];
        let out = m.embed(&texts, EmbedPurpose::Document, &ctx_with(rec.clone())).await.unwrap();
        assert_eq!(out.vectors.len(), 1);
        let ev = rec.events.lock();
        assert_eq!(ev[0], Event::Admit { model: "emb".into(), tokens: 64, op: "embed".into() }, "minimum estimate is 64");
        assert!(matches!(&ev[1], Event::Settle { failed: false, usage: Some(_), .. }));
        assert_eq!(estimate_embed_tokens(&["x".repeat(100)]), 100);
    }

    #[tokio::test]
    async fn embedding_refusal_and_failure() {
        let rec = Arc::new(Recorder { refuse: true, ..Default::default() });
        let e = FakeEmbeddings::new(8);
        let m = BudgetedEmbeddings::new(e);
        assert!(m.embed(&["a".into()], EmbedPurpose::Query, &ctx_with(rec)).await.is_err());
        assert_eq!(m.inner.calls().len(), 0);
    }
}
