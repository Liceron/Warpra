//! A tiny scripted chat model so the examples run offline (no keys, no network).
#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message, ModelResponse, NexuraError, ProviderCapabilities, Result, ToolCall, Usage};
use parking_lot::Mutex;
use serde_json::Value;

/// Plays back canned replies, one per model call.
pub struct FakeModel {
    replies: Mutex<VecDeque<ModelResponse>>,
}

impl FakeModel {
    pub fn new(replies: Vec<ModelResponse>) -> Arc<Self> {
        Arc::new(Self { replies: Mutex::new(replies.into()) })
    }
}

pub fn say(text: &str) -> ModelResponse {
    let mut r = ModelResponse::text(text);
    r.usage = Some(Usage::new(12, 4));
    r
}

pub fn call_tool(id: &str, name: &str, args: Value) -> ModelResponse {
    ModelResponse {
        message: Message::assistant_tool_calls(None, vec![ToolCall::new(id, name, args)]),
        usage: Some(Usage::new(20, 6)),
        finish_reason: Some("tool_calls".into()),
        response_id: None,
        response_model: None,
    }
}

#[async_trait]
impl ChatModel for FakeModel {
    fn model_id(&self) -> &str {
        "fake:model"
    }
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities { can_tools: true, reports_usage: true, ..Default::default() }
    }
    async fn generate(&self, _request: GenerationRequest, _ctx: &ExecutionContext) -> Result<ModelResponse> {
        self.replies.lock().pop_front().ok_or_else(|| NexuraError::Other("FakeModel has no more replies".into()))
    }
}
