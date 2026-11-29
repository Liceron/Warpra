//! `ModelSettings` and `UsageLimits`.

use nexura_core::{GenerationRequest, NexuraError, Result, ToolChoice, Usage};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Per-request model settings; `None` means "provider default".
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelSettings {
    /// Sampling temperature, `>= 0`.
    pub temperature: Option<f64>,
    /// Maximum completion tokens, `>= 1`.
    pub max_tokens: Option<u32>,
    /// Non-empty stop sequences.
    pub stop_sequences: Option<Vec<String>>,
    /// `"auto" | "required" | "none" | <tool name>`.
    pub tool_choice: Option<String>,
    /// Nucleus sampling, `0..=1`.
    pub top_p: Option<f64>,
    /// Sampling seed.
    pub seed: Option<i64>,
    /// Presence penalty, `-2..=2`.
    pub presence_penalty: Option<f64>,
    /// Frequency penalty, `-2..=2`.
    pub frequency_penalty: Option<f64>,
    /// `"minimal" | "low" | "medium" | "high"`.
    pub reasoning_effort: Option<String>,
    /// Extended-thinking budget tokens.
    pub thinking_budget_tokens: Option<u32>,
    /// Allow the model to emit several tool calls per reply.
    pub parallel_tool_calls: Option<bool>,
    /// Extra provider-specific request fields.
    pub extra: Option<Map<String, Value>>,
}

macro_rules! overlay {
    ($self:ident, $o:ident, $($f:ident),*) => {
        Self { $( $f: $o.$f.clone().or_else(|| $self.$f.clone()), )*
               extra: match (&$self.extra, &$o.extra) {
                   (None, None) => None,
                   (a, b) => { let mut m = a.clone().unwrap_or_default(); if let Some(b) = b { for (k, v) in b { m.insert(k.clone(), v.clone()); } } Some(m) }
               } }
    };
}

impl ModelSettings {
    /// Validate ranges (Python `SDKValidationError` equivalents).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(NexuraError::Validation(m));
        if let Some(t) = self.temperature {
            if !t.is_finite() || t < 0.0 {
                return bad(format!("temperature must be a number >= 0, got {t}"));
            }
        }
        if self.max_tokens == Some(0) {
            return bad("max_tokens must be an integer >= 1, got 0".into());
        }
        if let Some(p) = self.top_p {
            if !(0.0..=1.0).contains(&p) {
                return bad(format!("top_p must be between 0 and 1, got {p}"));
            }
        }
        for (name, v) in [("presence_penalty", self.presence_penalty), ("frequency_penalty", self.frequency_penalty)] {
            if let Some(p) = v {
                if !(-2.0..=2.0).contains(&p) {
                    return bad(format!("{name} must be between -2 and 2, got {p}"));
                }
            }
        }
        if let Some(s) = &self.stop_sequences {
            if s.iter().any(String::is_empty) {
                return bad("stop_sequences must contain non-empty strings".into());
            }
        }
        if let Some(e) = &self.reasoning_effort {
            if !["minimal", "low", "medium", "high"].contains(&e.as_str()) {
                return bad(format!("reasoning_effort must be one of minimal, low, medium, high, got '{e}'"));
            }
        }
        Ok(())
    }

    /// Field by field overlay: `other` wins where it is `Some`; `extra` maps merge.
    pub fn merged(&self, other: &ModelSettings) -> ModelSettings {
        overlay!(
            self,
            other,
            temperature,
            max_tokens,
            stop_sequences,
            tool_choice,
            top_p,
            seed,
            presence_penalty,
            frequency_penalty,
            reasoning_effort,
            thinking_budget_tokens,
            parallel_tool_calls
        )
    }

    /// Copy the settings into a generation request (`tool_choice` is set by the runner).
    pub fn apply(&self, req: &mut GenerationRequest) {
        req.temperature = self.temperature.map(|v| v as f32);
        req.max_tokens = self.max_tokens;
        if let Some(s) = &self.stop_sequences {
            req.stop_sequences = s.clone();
        }
        req.top_p = self.top_p.map(|v| v as f32);
        req.seed = self.seed;
        req.presence_penalty = self.presence_penalty.map(|v| v as f32);
        req.frequency_penalty = self.frequency_penalty.map(|v| v as f32);
        req.reasoning_effort = self.reasoning_effort.clone();
        req.thinking_budget_tokens = self.thinking_budget_tokens;
        req.parallel_tool_calls = self.parallel_tool_calls;
        req.extra = self.extra.clone();
    }

    /// Parsed `tool_choice`.
    pub fn tool_choice_parsed(&self) -> Option<ToolChoice> {
        self.tool_choice.as_deref().map(ToolChoice::parse)
    }
}

/// Run-wide limits checked after every billed model response.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageLimits {
    /// Max model requests.
    pub request_limit: Option<u64>,
    /// Max prompt tokens.
    pub input_tokens_limit: Option<u64>,
    /// Max completion tokens.
    pub output_tokens_limit: Option<u64>,
    /// Max total tokens.
    pub total_tokens_limit: Option<u64>,
    /// When false (default), a limit on a metric the provider did not report fails closed.
    pub allow_unknown_usage: bool,
}

impl UsageLimits {
    /// Check `requests` and `usage` against the limits.
    pub fn check(&self, requests: u64, usage: &Usage) -> Result<()> {
        if let Some(l) = self.request_limit {
            if requests > l {
                return Err(NexuraError::UsageLimitExceeded(format!("Usage limit 'request_limit' exceeded: {requests} > {l}.")));
            }
        }
        for (name, limit, value) in [
            ("input_tokens_limit", self.input_tokens_limit, usage.prompt_tokens),
            ("output_tokens_limit", self.output_tokens_limit, usage.completion_tokens),
            ("total_tokens_limit", self.total_tokens_limit, usage.total_tokens),
        ] {
            let Some(limit) = limit else { continue };
            match value {
                None if !self.allow_unknown_usage => {
                    return Err(NexuraError::UsageLimitExceeded(format!(
                        "Usage limit '{name} (usage not reported)' exceeded: -1 > {limit}."
                    )));
                }
                Some(v) if v > limit => {
                    return Err(NexuraError::UsageLimitExceeded(format!("Usage limit '{name}' exceeded: {v} > {limit}.")));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_and_validate() {
        let a = ModelSettings { temperature: Some(0.1), max_tokens: Some(5), ..Default::default() };
        let b = ModelSettings { temperature: Some(0.9), top_p: Some(0.5), ..Default::default() };
        let m = a.merged(&b);
        assert_eq!((m.temperature, m.max_tokens, m.top_p), (Some(0.9), Some(5), Some(0.5)));
        assert!(ModelSettings { temperature: Some(-1.0), ..Default::default() }.validate().is_err());
        assert!(ModelSettings { top_p: Some(2.0), ..Default::default() }.validate().is_err());
        assert!(ModelSettings { reasoning_effort: Some("x".into()), ..Default::default() }.validate().is_err());
        assert!(m.validate().is_ok());
    }

    #[test]
    fn limits_fail_closed() {
        let l = UsageLimits { total_tokens_limit: Some(10), ..Default::default() };
        assert!(l.check(1, &Usage::default()).unwrap_err().to_string().contains("usage not reported"));
        assert!(l.check(1, &Usage::new(5, 6)).is_err());
        assert!(l.check(1, &Usage::new(5, 5)).is_ok());
        let l = UsageLimits { request_limit: Some(1), allow_unknown_usage: true, total_tokens_limit: Some(1), ..Default::default() };
        assert!(l.check(2, &Usage::default()).is_err());
        assert!(l.check(1, &Usage::default()).is_ok());
    }
}
