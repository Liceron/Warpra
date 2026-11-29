//! [`TimeoutModel`]: bound model latency and map expiry to `ProviderTimeout`.

use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, NexuraError, ProviderCapabilities, Result,
};

/// Applies a timeout to the wrapped model.
///
/// * `generate`: the whole call must finish within the limit.
/// * `stream`: the limit applies to opening the stream (including the first delta) and then to the
///   idle gap before every further delta, so a long but steadily flowing stream is never cut.
///
/// The limit is `request.timeout` when the request carries one, otherwise the wrapper's default (if
/// any). Expiry becomes `NexuraError::ProviderTimeout` (retryable) naming the model, like the Python
/// provider base class.
pub struct TimeoutModel<M> {
    inner: M,
    default_timeout: Option<Duration>,
}

impl<M> TimeoutModel<M> {
    /// Wrap `inner` with a default timeout.
    pub fn new(inner: M, timeout: Duration) -> Self {
        Self { inner, default_timeout: Some(timeout) }
    }

    /// Wrap `inner` so that only per-request `GenerationRequest::timeout` values apply.
    pub fn per_request(inner: M) -> Self {
        Self { inner, default_timeout: None }
    }

    fn limit(&self, request: &GenerationRequest) -> Option<Duration> {
        request.timeout.or(self.default_timeout)
    }
}

fn expired(model_id: &str, limit: Duration) -> NexuraError {
    NexuraError::ProviderTimeout { provider: model_id.to_string(), seconds: limit.as_secs_f64() }
}

#[async_trait]
impl<M: ChatModel> ChatModel for TimeoutModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        match self.limit(&request) {
            None => self.inner.generate(request, ctx).await,
            Some(limit) => match tokio::time::timeout(limit, self.inner.generate(request, ctx)).await {
                Ok(r) => r,
                Err(_) => Err(expired(self.inner.model_id(), limit)),
            },
        }
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let Some(limit) = self.limit(&request) else {
            return self.inner.stream(request, ctx).await;
        };
        let id = self.inner.model_id().to_string();
        let mut inner = match tokio::time::timeout(limit, self.inner.stream(request, ctx)).await {
            Ok(r) => r?,
            Err(_) => return Err(expired(&id, limit)),
        };
        // Time-to-first-delta is part of "opening": fail here so retry/fallback can still act.
        let first = match tokio::time::timeout(limit, inner.next()).await {
            Ok(Some(Err(e))) => return Err(e),
            Ok(first) => first,
            Err(_) => return Err(expired(&id, limit)),
        };
        Ok(Box::pin(async_stream::try_stream! {
            if let Some(Ok(d)) = first {
                yield d;
            } else {
                return;
            }
            loop {
                match tokio::time::timeout(limit, inner.next()).await {
                    Ok(Some(item)) => yield item?,
                    Ok(None) => break,
                    Err(_) => Err(expired(&id, limit))?,
                }
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use nexura_core::{collect_stream, Message};
    use tokio::time::Instant;

    fn req() -> GenerationRequest {
        GenerationRequest::new(vec![Message::user("hi")])
    }

    #[tokio::test(start_paused = true)]
    async fn fast_call_passes_through() {
        let m = TimeoutModel::new(FakeChatModel::new([Response::text("ok").with_delay(Duration::from_secs(1))]), Duration::from_secs(5));
        assert_eq!(m.generate(req(), &ExecutionContext::new()).await.unwrap().message.text(), "ok");
    }

    #[tokio::test(start_paused = true)]
    async fn slow_call_maps_to_provider_timeout() {
        let m = TimeoutModel::new(
            FakeChatModel::new([Response::text("late").with_delay(Duration::from_secs(30))]).with_model_id("slowpoke"),
            Duration::from_secs(5),
        );
        let start = Instant::now();
        let e = m.generate(req(), &ExecutionContext::new()).await.unwrap_err();
        assert_eq!(start.elapsed(), Duration::from_secs(5));
        match &e {
            NexuraError::ProviderTimeout { provider, seconds } => {
                assert_eq!(provider, "slowpoke");
                assert_eq!(*seconds, 5.0);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(e.is_retryable());
    }

    #[tokio::test(start_paused = true)]
    async fn request_timeout_overrides_default() {
        let slow = FakeChatModel::new([Response::text("late").with_delay(Duration::from_secs(30))]);
        let m2 = TimeoutModel::new(slow, Duration::from_secs(100));
        let mut r = req();
        r.timeout = Some(Duration::from_secs(2));
        let start = Instant::now();
        assert!(matches!(m2.generate(r, &ExecutionContext::new()).await, Err(NexuraError::ProviderTimeout { .. })));
        assert_eq!(start.elapsed(), Duration::from_secs(2));
        // per_request without a request timeout means no limit at all
        let none = TimeoutModel::per_request(FakeChatModel::new([Response::text("late").with_delay(Duration::from_secs(500))]));
        assert!(none.generate(req(), &ExecutionContext::new()).await.is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn stream_idle_timeout_not_total_time() {
        // 4 deltas spaced 3s apart (total > 5s limit) must succeed.
        let fake = FakeChatModel::new([Response::text("abcdefghijkl").with_chunk_delay(Duration::from_secs(3))]).with_chunk_size(4);
        let m = TimeoutModel::new(fake, Duration::from_secs(5));
        let s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        assert_eq!(collect_stream(s).await.unwrap().message.text(), "abcdefghijkl");
    }

    #[tokio::test(start_paused = true)]
    async fn stream_stall_times_out() {
        let fake = FakeChatModel::new([Response::text("abcdefgh").with_chunk_delay(Duration::from_secs(9))]).with_chunk_size(4);
        let m = TimeoutModel::new(fake, Duration::from_secs(5));
        let s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        let e = collect_stream(s).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderTimeout { .. }));
    }

    #[tokio::test(start_paused = true)]
    async fn stream_open_timeout_is_returned_from_stream_call() {
        let fake = FakeChatModel::new([Response::text("x").with_delay(Duration::from_secs(60))]);
        let m = TimeoutModel::new(fake, Duration::from_secs(5));
        assert!(matches!(m.stream(req(), &ExecutionContext::new()).await, Err(NexuraError::ProviderTimeout { .. })));
    }
}
