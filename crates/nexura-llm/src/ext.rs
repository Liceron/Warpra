//! Fluent composition of the wrappers: `model.with_timeout(..).with_budget().with_retry(..)`.

use std::sync::Arc;
use std::time::Duration;

use nexura_core::ChatModel;

use crate::budgeted::BudgetedModel;
use crate::cache::{CachingModel, ResponseCache};
use crate::ledger::{MeteredModel, UsageLedger};
use crate::ratelimit::{RateLimitedModel, RateLimiter};
use crate::retry::{RetryPolicy, RetryingModel};
use crate::timeout::TimeoutModel;

/// Builder-style methods available on every [`ChatModel`] (including `Arc<dyn ChatModel>`).
///
/// Each call wraps the model it is called on, so the *last* call is the outermost layer. The
/// recommended order mirrors the Python SDK, where retry sits outside everything and every attempt
/// is separately rate limited, admitted against the budget and timed:
///
/// ```text
/// let model = provider_model
///     .with_timeout(Duration::from_secs(60))   // innermost: bounds one attempt
///     .with_budget()                           // admit/settle per attempt
///     .with_rate_limit(limiter)                // wait for a slot per attempt
///     .with_retry(RetryPolicy::default())      // retry transient failures
///     .with_cache(cache);                      // outermost: hits skip everything above
/// ```
pub trait ChatModelExt: ChatModel + Sized {
    /// Retry transient failures (see [`RetryingModel`]).
    fn with_retry(self, policy: RetryPolicy) -> RetryingModel<Self> {
        RetryingModel::new(self, policy)
    }

    /// Bound latency (see [`TimeoutModel`]).
    fn with_timeout(self, timeout: Duration) -> TimeoutModel<Self> {
        TimeoutModel::new(self, timeout)
    }

    /// Pace calls through a shared limiter (see [`RateLimitedModel`]).
    fn with_rate_limit(self, limiter: Arc<RateLimiter>) -> RateLimitedModel<Self> {
        RateLimitedModel::new(self, limiter)
    }

    /// Enforce the context's budget (see [`BudgetedModel`]).
    fn with_budget(self) -> BudgetedModel<Self> {
        BudgetedModel::new(self)
    }

    /// Cache responses (see [`CachingModel`]).
    fn with_cache(self, cache: Arc<dyn ResponseCache>) -> CachingModel<Self> {
        CachingModel::new(self, cache)
    }

    /// Record every call in a ledger (see [`MeteredModel`]).
    fn with_metering(self, ledger: Arc<UsageLedger>) -> MeteredModel<Self> {
        MeteredModel::new(self, ledger)
    }

    /// Erase the concrete type.
    fn into_arc(self) -> Arc<dyn ChatModel>
    where
        Self: 'static,
    {
        Arc::new(self)
    }
}

impl<M: ChatModel + Sized> ChatModelExt for M {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{BudgetLimits, SharedBudget};
    use crate::cache::MemoryCache;
    use crate::fake::{FakeChatModel, Response};
    use crate::retry::Jitter;
    use nexura_core::{ExecutionContext, GenerationRequest, Message, NexuraError};

    #[tokio::test(start_paused = true)]
    async fn full_stack_composes() {
        let fake = Arc::new(
            FakeChatModel::new(vec![Response::server_error(503), Response::text("hello").with_tokens(10, 5)]).with_model_id("mock-model"),
        );
        let ledger = Arc::new(UsageLedger::new());
        let budget = SharedBudget::with_limits(BudgetLimits::tokens(1_000_000)).unwrap();
        let limiter = RateLimiter::builder().requests_per_minute(100).build().unwrap();
        let model = fake
            .clone()
            .with_metering(ledger.clone())
            .with_timeout(Duration::from_secs(30))
            .with_budget()
            .with_rate_limit(limiter)
            .with_retry(RetryPolicy::new().jitter(Jitter::None))
            .with_cache(Arc::new(MemoryCache::new(10)))
            .into_arc();
        let ctx = ExecutionContext::new().with_budget(budget.clone());
        let req = GenerationRequest::new(vec![Message::user("hi")]);
        assert_eq!(model.generate(req.clone(), &ctx).await.unwrap().message.text(), "hello");
        assert_eq!(model.generate(req, &ctx).await.unwrap().message.text(), "hello");
        assert_eq!(fake.call_count(), 2, "one failed attempt, one success, then a cache hit");
        assert_eq!(budget.status().committed_tokens, 15);
        assert_eq!(budget.open_reservations(), 0);
        assert_eq!(ledger.total().calls, 2);
        assert_eq!(ledger.total().failed_calls, 1);
    }

    #[tokio::test]
    async fn arc_dyn_models_can_be_wrapped() {
        let m: Arc<dyn ChatModel> = Arc::new(FakeChatModel::new(vec![Response::auth_error()]));
        let wrapped = m.with_retry(RetryPolicy::new());
        let e = wrapped.generate(GenerationRequest::new(vec![Message::user("x")]), &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
    }
}
