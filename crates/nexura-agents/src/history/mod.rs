//! History processors: shape what the model sees each turn without touching the stored
//! transcript. Built-ins cut only at user-message boundaries so a tool call is never separated
//! from its result.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Message, NexuraError, Result, Role};

use crate::context::RunContext;

mod summarize;

pub use summarize::{compact_context, summarize_older_turns, CompactOptions, OnSummaryError, SummarizeOptions};

/// Output-retry feedback prefix (a user message that continues the current turn).
pub const OUTPUT_RETRY_PREFIX: &str = "Your response did not match the required JSON schema: ";
/// Output-retry feedback suffix.
pub const OUTPUT_RETRY_SUFFIX: &str = "\nRespond again with only the JSON object.";
/// Output-validator retry prefix.
pub const VALIDATOR_RETRY_PREFIX: &str = "Your answer was not accepted: ";
/// Output-validator retry suffix.
pub const VALIDATOR_RETRY_SUFFIX: &str = "\nPlease answer again.";
/// Prefix of the message carrying files returned by tools.
pub const TOOL_FILES_PREFIX: &str = "Files returned by tools in the previous step:";

/// A transformation of the per-call transcript snapshot.
#[async_trait]
pub trait HistoryProcessor: Send + Sync {
    /// Name used in validation errors.
    fn name(&self) -> String;
    /// Return the messages the model should see.
    async fn process(&self, ctx: &RunContext, messages: Vec<Message>) -> Result<Vec<Message>>;
}

/// Shared processor handle.
pub type DynHistoryProcessor = Arc<dyn HistoryProcessor>;

struct FnProcessor<F> {
    name: String,
    f: F,
}

#[async_trait]
impl<F> HistoryProcessor for FnProcessor<F>
where
    F: Fn(Vec<Message>) -> Result<Vec<Message>> + Send + Sync,
{
    fn name(&self) -> String {
        self.name.clone()
    }
    async fn process(&self, _ctx: &RunContext, messages: Vec<Message>) -> Result<Vec<Message>> {
        (self.f)(messages)
    }
}

/// Build a processor from a synchronous closure.
pub fn history_fn(name: impl Into<String>, f: impl Fn(Vec<Message>) -> Result<Vec<Message>> + Send + Sync + 'static) -> DynHistoryProcessor {
    Arc::new(FnProcessor { name: name.into(), f })
}

/// Run `processors` in order, validating each result.
pub async fn apply_processors(processors: &[DynHistoryProcessor], ctx: &RunContext, messages: Vec<Message>) -> Result<Vec<Message>> {
    let mut current = messages;
    for p in processors {
        let answered: HashSet<String> = current.iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.clone()).collect();
        let name = p.name();
        let out = match p.process(ctx, current).await {
            Ok(o) => o,
            Err(NexuraError::Validation(m)) => return Err(NexuraError::Validation(m)),
            Err(e) => return Err(NexuraError::Validation(format!("History processor '{name}' failed: {e}"))),
        };
        if !out.iter().any(|m| m.role != Role::System) {
            return Err(NexuraError::Validation(format!("History processor '{name}' removed every message.")));
        }
        check_tool_pairs(&out, &name, &answered)?;
        current = out;
    }
    Ok(current)
}

pub(crate) fn check_tool_pairs(messages: &[Message], name: &str, answered: &HashSet<String>) -> Result<()> {
    let mut asked: Vec<String> = Vec::new();
    for m in messages {
        if m.role == Role::Assistant {
            asked.extend(m.tool_calls.iter().map(|t| t.id.clone()));
        } else if m.role == Role::Tool {
            let id = m.tool_call_id.clone().unwrap_or_default();
            if !asked.contains(&id) {
                return Err(NexuraError::Validation(format!(
                    "History processor '{name}' kept the result of tool call '{id}' but dropped the call; cut at user messages instead."
                )));
            }
        }
    }
    let kept: HashSet<&str> = messages.iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.as_deref()).collect();
    let mut lost: Vec<&String> = asked.iter().filter(|i| answered.contains(*i) && !kept.contains(i.as_str())).collect();
    lost.sort();
    if let Some(id) = lost.first() {
        return Err(NexuraError::Validation(format!(
            "History processor '{name}' kept tool call '{id}' but dropped its result; cut at user messages instead."
        )));
    }
    Ok(())
}

/// True for runner-generated feedback that continues the current turn.
pub fn is_retry_feedback(m: &Message) -> bool {
    let t = m.text();
    (t.starts_with(OUTPUT_RETRY_PREFIX) && t.ends_with(OUTPUT_RETRY_SUFFIX))
        || (t.starts_with(VALIDATOR_RETRY_PREFIX) && t.ends_with(VALIDATOR_RETRY_SUFFIX))
        || t.starts_with(TOOL_FILES_PREFIX)
}

fn split(messages: Vec<Message>) -> (Vec<Message>, Vec<Vec<Message>>) {
    let mut head = Vec::new();
    let mut turns: Vec<Vec<Message>> = Vec::new();
    let mut in_head = true;
    for m in messages {
        if in_head && m.role == Role::System {
            head.push(m);
            continue;
        }
        in_head = false;
        if (m.role == Role::User && !is_retry_feedback(&m)) || turns.is_empty() {
            turns.push(vec![m]);
        } else if let Some(last) = turns.last_mut() {
            last.push(m);
        }
    }
    (head, turns)
}

/// Keep the system messages and the last `n` user turns (with their tool calls).
pub fn keep_last_turns(n: usize) -> Result<DynHistoryProcessor> {
    if n < 1 {
        return Err(NexuraError::Validation(format!("keep_last_turns needs an integer n >= 1, got {n}.")));
    }
    Ok(history_fn("keep_last_turns", move |messages| {
        let (head, turns) = split(messages);
        let start = turns.len().saturating_sub(n);
        Ok(head.into_iter().chain(turns.into_iter().skip(start).flatten()).collect())
    }))
}

/// Offline token estimator (no tokenizer dependency): Latin runs `ceil(len/4)` (min 1 per run),
/// CJK/Hiragana/Katakana/Hangul 2 per char, Indic and Arabic 2 per char, emoji 3 per char.
pub fn estimate_tokens(text: &str) -> usize {
    fn class(c: char) -> u8 {
        let u = c as u32;
        match u {
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x30FF | 0xAC00..=0xD7AF | 0x0900..=0x0DFF | 0x0600..=0x06FF => 2,
            0x1F300..=0x1FAFF | 0x2600..=0x27BF | 0x1F000..=0x1F2FF => 3,
            _ => 0,
        }
    }
    let mut total = 0usize;
    let mut run = 0usize;
    for c in text.chars() {
        let k = class(c);
        if k == 0 {
            run += 1;
        } else {
            if run > 0 {
                total += run.div_ceil(4).max(1);
                run = 0;
            }
            total += k as usize;
        }
    }
    if run > 0 {
        total += run.div_ceil(4).max(1);
    }
    if !text.is_empty() {
        total = total.max(1);
    }
    total
}

/// Estimated tokens of one message: content, tool-call arguments and a small overhead.
pub fn message_tokens(m: &Message) -> usize {
    let mut total = 4 + estimate_tokens(m.text());
    for tc in &m.tool_calls {
        total += estimate_tokens(&tc.name) + estimate_tokens(&tc.arguments_string());
    }
    total
}

/// Drop the oldest user turns until the estimated size fits `max_tokens`. System messages and
/// the current turn are always kept, even if they alone exceed the budget.
pub fn fit_token_budget(max_tokens: usize) -> Result<DynHistoryProcessor> {
    if max_tokens < 1 {
        return Err(NexuraError::Validation(format!("fit_token_budget needs max_tokens >= 1, got {max_tokens}.")));
    }
    Ok(history_fn("fit_token_budget", move |messages| {
        let (head, turns) = split(messages);
        let sizes: Vec<usize> = turns.iter().map(|t| t.iter().map(message_tokens).sum()).collect();
        let mut total: usize = head.iter().map(message_tokens).sum::<usize>() + sizes.iter().sum::<usize>();
        let mut start = 0;
        while total > max_tokens && start + 1 < turns.len() {
            total -= sizes[start];
            start += 1;
        }
        Ok(head.into_iter().chain(turns.into_iter().skip(start).flatten()).collect())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{ToolCall, ToolResult};

    fn convo() -> Vec<Message> {
        let call = ToolCall::new("c1", "f", serde_json::json!({}));
        vec![
            Message::system("sys"),
            Message::user("one"),
            Message::assistant("a1"),
            Message::user("two"),
            Message::assistant_tool_calls(None, vec![call]),
            Message::tool(&ToolResult { tool_call_id: "c1".into(), name: "f".into(), content: "r".into(), is_error: false }),
            Message::assistant("a2"),
            Message::user("three"),
            Message::user(format!("{OUTPUT_RETRY_PREFIX}bad{OUTPUT_RETRY_SUFFIX}")),
        ]
    }

    #[tokio::test]
    async fn keep_last_turns_cuts_at_user_messages() {
        let ctx = RunContext::new("r", "a");
        let out = apply_processors(&[keep_last_turns(2).unwrap()], &ctx, convo()).await.unwrap();
        let texts: Vec<&str> = out.iter().map(Message::text).collect();
        assert_eq!(texts[0], "sys");
        assert_eq!(texts[1], "two");
        assert!(out.iter().any(|m| m.role == Role::Tool));
        assert!(out.last().unwrap().text().starts_with(OUTPUT_RETRY_PREFIX));
        assert!(!texts.contains(&"one"));
    }

    #[tokio::test]
    async fn fit_budget_keeps_current_turn() {
        let ctx = RunContext::new("r", "a");
        let out = apply_processors(&[fit_token_budget(1).unwrap()], &ctx, convo()).await.unwrap();
        assert_eq!(out[0].text(), "sys");
        assert_eq!(out[1].text(), "three");
        assert_eq!(out.len(), 3);
    }

    #[tokio::test]
    async fn broken_pairs_rejected() {
        let ctx = RunContext::new("r", "a");
        let cut = history_fn("cut", |m| Ok(m.into_iter().filter(|x| x.role != Role::Assistant || !x.has_tool_calls()).collect()));
        let e = apply_processors(&[cut], &ctx, convo()).await.unwrap_err().to_string();
        assert!(e.contains("kept the result of tool call 'c1' but dropped the call"), "{e}");
        let empty = history_fn("empty", |_| Ok(vec![Message::system("s")]));
        assert!(apply_processors(&[empty], &ctx, convo()).await.unwrap_err().to_string().contains("removed every message"));
    }

    #[test]
    fn estimator() {
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        assert_eq!(estimate_tokens("a"), 1);
        assert_eq!(estimate_tokens("你好"), 4);
        assert_eq!(estimate_tokens(""), 0);
    }
}
