//! Small helpers shared by the wrappers: stream peeking, delta synthesis and capability merging.

use std::time::Duration;

use futures::stream::{self, StreamExt};
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, NexuraError, ProviderCapabilities, Result,
    StreamDelta,
};

/// Split `text` into chunks of at most `size` characters (never splitting a UTF-8 character).
pub(crate) fn chunk_str(text: &str, size: usize) -> Vec<String> {
    let size = size.max(1);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut n = 0;
    for ch in text.chars() {
        cur.push(ch);
        n += 1;
        if n == size {
            out.push(std::mem::take(&mut cur));
            n = 0;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Turn a complete [`ModelResponse`] into the delta sequence a streaming provider would emit.
///
/// Order: provider data, text chunks, tool-call fragments (id and name in the first fragment of
/// each call, JSON arguments split across the rest), usage, finish. Feeding the result to
/// [`nexura_core::collect_stream`] reproduces the response.
pub fn response_to_deltas(response: &ModelResponse, chunk_size: usize) -> Vec<StreamDelta> {
    let mut out = Vec::new();
    let msg = &response.message;
    if let Some(serde_json::Value::Object(map)) = &msg.provider_data {
        for (k, v) in map {
            out.push(StreamDelta::ProviderData { key: k.clone(), value: v.clone() });
        }
    }
    for piece in chunk_str(msg.text(), chunk_size) {
        out.push(StreamDelta::TextDelta { text: piece });
    }
    for (index, call) in msg.tool_calls.iter().enumerate() {
        let raw = call.arguments_string();
        let mut pieces = chunk_str(&raw, chunk_size);
        if pieces.is_empty() {
            pieces.push(String::new());
        }
        for (n, piece) in pieces.into_iter().enumerate() {
            out.push(StreamDelta::ToolCallDelta {
                index,
                id: (n == 0).then(|| call.id.clone()),
                name: (n == 0).then(|| call.name.clone()),
                arguments_delta: Some(piece),
            });
        }
    }
    if let Some(u) = &response.usage {
        out.push(StreamDelta::Usage { usage: u.clone() });
    }
    out.push(StreamDelta::Finish {
        reason: response.finish_reason.clone(),
        response_id: response.response_id.clone(),
        response_model: response.response_model.clone(),
    });
    out
}

/// Open a model stream and wait for its first item.
///
/// A failure of the `stream()` call itself or of the first item is returned as `Err`, which is the
/// "nothing was yielded yet" window in which retry and fallback are safe. On success the returned
/// stream replays the first item followed by the rest.
pub(crate) async fn open_stream<M: ChatModel + ?Sized>(
    model: &M,
    request: GenerationRequest,
    ctx: &ExecutionContext,
) -> Result<BoxDeltaStream> {
    let work = async {
        let mut s = model.stream(request, ctx).await?;
        match s.next().await {
            None => Ok(Box::pin(stream::empty()) as BoxDeltaStream),
            Some(Err(e)) => Err(e),
            Some(Ok(first)) => Ok(Box::pin(stream::once(std::future::ready(Ok(first))).chain(s)) as BoxDeltaStream),
        }
    };
    tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => Err(NexuraError::StreamCancelled(format!("streaming cancelled for '{}'", model.model_id()))),
        r = work => r,
    }
}

/// Sleep for `d`, returning [`NexuraError::Cancelled`] if the context is cancelled first.
pub(crate) async fn cancellable_sleep(d: Duration, ctx: &ExecutionContext) -> Result<()> {
    if d.is_zero() {
        return ctx.check_cancelled();
    }
    tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => Err(NexuraError::Cancelled),
        _ = tokio::time::sleep(d) => Ok(()),
    }
}

/// Capabilities every model shares: a feature is on only if it is on for all of them.
pub(crate) fn intersect_capabilities(caps: impl IntoIterator<Item = ProviderCapabilities>) -> ProviderCapabilities {
    let mut iter = caps.into_iter();
    let Some(first) = iter.next() else {
        return ProviderCapabilities::default();
    };
    iter.fold(first, |a, b| ProviderCapabilities {
        can_generate: a.can_generate && b.can_generate,
        can_stream: a.can_stream && b.can_stream,
        can_embed: a.can_embed && b.can_embed,
        can_tools: a.can_tools && b.can_tools,
        can_structured_output: a.can_structured_output && b.can_structured_output,
        can_multimodal: a.can_multimodal && b.can_multimodal,
        reports_usage: a.reports_usage && b.reports_usage,
    })
}

/// Total tokens a call reported (never guessed: unknown counts as 0).
pub(crate) fn usage_tokens(usage: Option<&nexura_core::Usage>) -> u64 {
    match usage {
        None => 0,
        Some(u) => match u.total_tokens {
            Some(t) => t,
            None => u.prompt_tokens.unwrap_or(0) + u.completion_tokens.unwrap_or(0),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_respects_char_boundaries() {
        assert_eq!(chunk_str("héllo wörld", 4), vec!["héll", "o wö", "rld"]);
        assert!(chunk_str("", 3).is_empty());
        assert_eq!(chunk_str("abc", 0), vec!["a", "b", "c"]);
    }
}
