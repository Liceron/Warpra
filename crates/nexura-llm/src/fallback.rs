//! [`FallbackModel`]: try a list of models in order.

use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, NexuraError, ProviderCapabilities, Result,
};
use parking_lot::Mutex;

use crate::util::{intersect_capabilities, open_stream};

type Predicate = Arc<dyn Fn(&NexuraError) -> bool + Send + Sync>;

/// The default set of errors that trigger a fallback: every provider-side failure (rate limit,
/// 4xx rejection, content filter, context length, 5xx, invalid response, timeout, malformed tool
/// call, missing capability) and transport errors. Authentication errors never fall back (a bad
/// key is reported, not hidden), and neither do cancellation, validation or budget errors.
pub fn default_fallback_on(err: &NexuraError) -> bool {
    matches!(
        err,
        NexuraError::ProviderRateLimited { .. }
            | NexuraError::ProviderClient { .. }
            | NexuraError::ProviderContentFilter { .. }
            | NexuraError::ProviderContextLength { .. }
            | NexuraError::ProviderServer { .. }
            | NexuraError::ProviderResponse { .. }
            | NexuraError::ProviderTimeout { .. }
            | NexuraError::MalformedToolCallArguments { .. }
            | NexuraError::Capability { .. }
            | NexuraError::ModelTimeout
            | NexuraError::Http(_)
    )
}

/// Tries each model in order and returns the first success.
///
/// * Authentication errors are always returned immediately.
/// * Errors for which the `fallback_on` predicate is false are returned immediately.
/// * `stream` falls back only before the first delta is delivered; afterwards the failure is
///   passed through because switching models would contradict output the caller already has.
/// * When every model failed, one `NexuraError::Other` summarising each failure is returned
///   (code `ERROR`, not retryable). A single-model chain returns that model's error unchanged.
///
/// `model_id` and cost accounting use the first (primary) model's id; [`last_used`](Self::last_used)
/// tells which model actually answered. Wrap each member in its own [`crate::RetryingModel`] to
/// retry before failing over: `FallbackModel::new(vec![retrying_primary, retrying_secondary])`.
pub struct FallbackModel {
    models: Vec<Arc<dyn ChatModel>>,
    fallback_on: Predicate,
    last_used: Mutex<Option<usize>>,
}

impl FallbackModel {
    /// A chain over `models` (must not be empty).
    pub fn new(models: Vec<Arc<dyn ChatModel>>) -> Result<Self> {
        if models.is_empty() {
            return Err(NexuraError::validation("FallbackModel needs at least one model."));
        }
        Ok(Self { models, fallback_on: Arc::new(default_fallback_on), last_used: Mutex::new(None) })
    }

    /// Replace the predicate deciding which errors move on to the next model.
    pub fn fallback_on(mut self, f: impl Fn(&NexuraError) -> bool + Send + Sync + 'static) -> Self {
        self.fallback_on = Arc::new(f);
        self
    }

    /// Id of the model that produced the most recent successful response (or opened stream).
    pub fn last_used(&self) -> Option<String> {
        self.last_used.lock().map(|i| self.models[i].model_id().to_string())
    }

    /// Number of models in the chain.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Always false: a chain has at least one model.
    pub fn is_empty(&self) -> bool {
        false
    }

    fn should_fall_back(&self, e: &NexuraError) -> bool {
        !matches!(e, NexuraError::ProviderAuth { .. }) && (self.fallback_on)(e)
    }

    fn exhausted(&self, mut errors: Vec<(String, NexuraError)>) -> NexuraError {
        if errors.len() == 1 {
            return errors.remove(0).1;
        }
        let summary = errors.iter().map(|(id, e)| format!("{id}: {} ({e})", e.code())).collect::<Vec<_>>().join("; ");
        NexuraError::Other(format!("All {} fallback models failed ({summary})", errors.len()))
    }
}

#[async_trait]
impl ChatModel for FallbackModel {
    fn model_id(&self) -> &str {
        self.models[0].model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        intersect_capabilities(self.models.iter().map(|m| m.capabilities()))
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        let mut errors = Vec::new();
        for (i, model) in self.models.iter().enumerate() {
            ctx.check_cancelled()?;
            match model.generate(request.clone(), ctx).await {
                Ok(r) => {
                    *self.last_used.lock() = Some(i);
                    return Ok(r);
                }
                Err(e) if self.should_fall_back(&e) => {
                    tracing::debug!(model = model.model_id(), code = e.code(), "falling back");
                    errors.push((model.model_id().to_string(), e));
                }
                Err(e) => return Err(e),
            }
        }
        Err(self.exhausted(errors))
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let mut errors = Vec::new();
        for (i, model) in self.models.iter().enumerate() {
            ctx.check_cancelled()?;
            match open_stream(model, request.clone(), ctx).await {
                Ok(s) => {
                    *self.last_used.lock() = Some(i);
                    return Ok(s);
                }
                Err(e) if self.should_fall_back(&e) => {
                    tracing::debug!(model = model.model_id(), code = e.code(), "falling back (stream)");
                    errors.push((model.model_id().to_string(), e));
                }
                Err(e) => return Err(e),
            }
        }
        Err(self.exhausted(errors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use futures::StreamExt;
    use nexura_core::{collect_stream, Message};

    fn req() -> GenerationRequest {
        GenerationRequest::new(vec![Message::user("hi")])
    }

    fn chain(models: Vec<Arc<FakeChatModel>>) -> FallbackModel {
        FallbackModel::new(models.into_iter().map(|m| m as Arc<dyn ChatModel>).collect()).unwrap()
    }

    #[test]
    fn empty_chain_is_rejected() {
        assert!(FallbackModel::new(vec![]).is_err());
    }

    #[tokio::test]
    async fn first_success_wins_and_later_models_untouched() {
        let a = Arc::new(FakeChatModel::new(["from a"]).with_model_id("a"));
        let b = Arc::new(FakeChatModel::new(["from b"]).with_model_id("b"));
        let m = chain(vec![a.clone(), b.clone()]);
        assert_eq!(m.generate(req(), &ExecutionContext::new()).await.unwrap().message.text(), "from a");
        assert_eq!(b.call_count(), 0);
        assert_eq!(m.last_used().as_deref(), Some("a"));
        assert_eq!(m.model_id(), "a");
    }

    #[tokio::test]
    async fn falls_through_in_order() {
        let a = Arc::new(FakeChatModel::new(vec![Response::server_error(500)]).with_model_id("a"));
        let b = Arc::new(FakeChatModel::new(vec![Response::rate_limited(None)]).with_model_id("b"));
        let c = Arc::new(FakeChatModel::new(["from c"]).with_model_id("c"));
        let m = chain(vec![a.clone(), b.clone(), c.clone()]);
        assert_eq!(m.generate(req(), &ExecutionContext::new()).await.unwrap().message.text(), "from c");
        assert_eq!((a.call_count(), b.call_count(), c.call_count()), (1, 1, 1));
        assert_eq!(m.last_used().as_deref(), Some("c"));
    }

    #[tokio::test]
    async fn client_errors_fall_back_by_default_but_auth_never_does() {
        let a = Arc::new(FakeChatModel::new(vec![Response::client_error(400)]));
        let b = Arc::new(FakeChatModel::new(["b"]));
        assert_eq!(chain(vec![a, b.clone()]).generate(req(), &ExecutionContext::new()).await.unwrap().message.text(), "b");

        let a = Arc::new(FakeChatModel::new(vec![Response::auth_error()]));
        let b = Arc::new(FakeChatModel::new(["b"]));
        let e = chain(vec![a, b.clone()]).generate(req(), &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        assert_eq!(b.call_count(), 0);
    }

    #[tokio::test]
    async fn custom_predicate_limits_fallback() {
        let a = Arc::new(FakeChatModel::new(vec![Response::server_error(500)]));
        let b = Arc::new(FakeChatModel::new(["b"]));
        let m = chain(vec![a, b.clone()]).fallback_on(|e| matches!(e, NexuraError::ProviderRateLimited { .. }));
        let e = m.generate(req(), &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { .. }));
        assert_eq!(b.call_count(), 0);
    }

    #[tokio::test]
    async fn all_failed_summarises_each_error() {
        let a = Arc::new(FakeChatModel::new(vec![Response::server_error(500)]).with_model_id("a"));
        let b = Arc::new(FakeChatModel::new(vec![Response::timeout()]).with_model_id("b"));
        let e = chain(vec![a, b]).generate(req(), &ExecutionContext::new()).await.unwrap_err();
        let s = e.to_string();
        assert!(s.contains("All 2 fallback models failed"), "{s}");
        assert!(s.contains("a: PROVIDER_SERVER_ERROR") && s.contains("b: PROVIDER_TIMEOUT"), "{s}");
        assert!(!e.is_retryable());
    }

    #[tokio::test]
    async fn single_model_chain_returns_original_error() {
        let a = Arc::new(FakeChatModel::new(vec![Response::server_error(502)]));
        let e = chain(vec![a]).generate(req(), &ExecutionContext::new()).await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderServer { status: 502, .. }));
    }

    #[tokio::test]
    async fn cancelled_context_stops_chain() {
        let a = Arc::new(FakeChatModel::new(["a"]));
        let ctx = ExecutionContext::new();
        ctx.cancel.cancel();
        assert!(matches!(chain(vec![a.clone()]).generate(req(), &ctx).await, Err(NexuraError::Cancelled)));
        assert_eq!(a.call_count(), 0);
    }

    #[tokio::test]
    async fn stream_falls_back_before_first_delta() {
        let a = Arc::new(FakeChatModel::new(vec![Response::server_error(500)]));
        let b = Arc::new(FakeChatModel::new(["streamed from b"]).with_model_id("b"));
        let m = chain(vec![a, b]);
        let s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        assert_eq!(collect_stream(s).await.unwrap().message.text(), "streamed from b");
        assert_eq!(m.last_used().as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn stream_does_not_fall_back_after_content() {
        let a = Arc::new(FakeChatModel::new(vec![Response::partial_then_error("abcdefgh", || NexuraError::Http("cut".into()))]).with_chunk_size(4));
        let b = Arc::new(FakeChatModel::new(["b"]));
        let m = chain(vec![a, b.clone()]);
        let mut s = m.stream(req(), &ExecutionContext::new()).await.unwrap();
        let mut last = None;
        while let Some(d) = s.next().await {
            last = Some(d);
        }
        assert!(matches!(last, Some(Err(NexuraError::Http(_)))));
        assert_eq!(b.call_count(), 0);
    }

    #[tokio::test]
    async fn capabilities_are_intersected() {
        let a = Arc::new(FakeChatModel::new(["a"]));
        let b = Arc::new(
            FakeChatModel::new(["b"]).with_capabilities(ProviderCapabilities { can_stream: false, can_tools: false, ..ProviderCapabilities::full_chat() }),
        );
        let caps = chain(vec![a, b]).capabilities();
        assert!(caps.can_generate && !caps.can_stream && !caps.can_tools && caps.can_multimodal);
    }
}
