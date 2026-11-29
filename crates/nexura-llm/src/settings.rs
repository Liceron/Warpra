//! [`ModelSettings`] and [`UsageLimits`], mirroring the Python SDK's `limits.py`.

use nexura_core::{GenerationRequest, NexuraError, Result, ToolChoice, Usage};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Allowed values of `reasoning_effort`.
pub const REASONING_EFFORTS: [&str; 4] = ["minimal", "low", "medium", "high"];

/// Hard caps checked after every model call. `None` means unlimited.
///
/// Unknown token counts are not treated as zero: when a token limit is set and the model did not
/// report that count, the check fails closed unless `allow_unknown_usage` is set.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageLimits {
    /// Maximum number of model requests.
    #[serde(default)]
    pub request_limit: Option<u64>,
    /// Maximum prompt tokens.
    #[serde(default)]
    pub input_tokens_limit: Option<u64>,
    /// Maximum completion tokens.
    #[serde(default)]
    pub output_tokens_limit: Option<u64>,
    /// Maximum total tokens.
    #[serde(default)]
    pub total_tokens_limit: Option<u64>,
    /// Do not fail when a limited count was not reported.
    #[serde(default)]
    pub allow_unknown_usage: bool,
}

impl UsageLimits {
    /// No limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cap the number of requests.
    pub fn request_limit(mut self, n: u64) -> Self {
        self.request_limit = Some(n);
        self
    }

    /// Cap prompt tokens.
    pub fn input_tokens_limit(mut self, n: u64) -> Self {
        self.input_tokens_limit = Some(n);
        self
    }

    /// Cap completion tokens.
    pub fn output_tokens_limit(mut self, n: u64) -> Self {
        self.output_tokens_limit = Some(n);
        self
    }

    /// Cap total tokens.
    pub fn total_tokens_limit(mut self, n: u64) -> Self {
        self.total_tokens_limit = Some(n);
        self
    }

    /// Allow limited counts to be unreported.
    pub fn allow_unknown_usage(mut self, allow: bool) -> Self {
        self.allow_unknown_usage = allow;
        self
    }

    /// Fail with `UsageLimitExceeded` if `requests` or the accumulated `usage` exceed a limit.
    pub fn check(&self, requests: u64, usage: &Usage) -> Result<()> {
        if let Some(limit) = self.request_limit {
            if requests > limit {
                return Err(NexuraError::UsageLimitExceeded(format!("request_limit: {requests} > {limit}")));
            }
        }
        for (name, limit, value) in [
            ("input_tokens_limit", self.input_tokens_limit, usage.prompt_tokens),
            ("output_tokens_limit", self.output_tokens_limit, usage.completion_tokens),
            ("total_tokens_limit", self.total_tokens_limit, usage.total_tokens),
        ] {
            let Some(limit) = limit else { continue };
            match value {
                None if self.allow_unknown_usage => {}
                None => return Err(NexuraError::UsageLimitExceeded(format!("{name} (usage not reported): limit {limit}"))),
                Some(v) if v > limit => return Err(NexuraError::UsageLimitExceeded(format!("{name}: {v} > {limit}"))),
                Some(_) => {}
            }
        }
        Ok(())
    }
}

/// Generation settings forwarded to models. `None` means "the model's default".
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelSettings {
    /// Sampling temperature, `>= 0`.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Maximum completion tokens, `>= 1`.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Stop sequences (non-empty strings).
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    /// `auto`, `required`, `none`, or a tool name.
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// Nucleus sampling, `0..=1`.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k sampling.
    #[serde(default)]
    pub top_k: Option<u32>,
    /// Sampling seed.
    #[serde(default)]
    pub seed: Option<i64>,
    /// Presence penalty, `-2..=2`.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty, `-2..=2`.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// `minimal`, `low`, `medium` or `high` (OpenAI reasoning models).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Anthropic extended-thinking / Gemini thinking budget (0 turns Gemini thinking off).
    #[serde(default)]
    pub thinking_budget_tokens: Option<u32>,
    /// Extra provider-specific request fields, merged into the request body last.
    #[serde(default)]
    pub extra: Option<Map<String, Value>>,
}

fn check_range(name: &str, v: Option<f32>, low: f32, high: f32) -> Result<()> {
    match v {
        Some(x) if !(x.is_finite() && x >= low && x <= high) => {
            Err(NexuraError::validation(format!("{name} must be a number from {low} to {high}, got {x}")))
        }
        _ => Ok(()),
    }
}

impl ModelSettings {
    /// All defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the temperature.
    pub fn temperature(mut self, t: f32) -> Self {
        self.temperature = Some(t);
        self
    }

    /// Set the completion token cap.
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Set the stop sequences.
    pub fn stop_sequences<S: Into<String>>(mut self, s: impl IntoIterator<Item = S>) -> Self {
        self.stop_sequences = Some(s.into_iter().map(Into::into).collect());
        self
    }

    /// Set the tool choice.
    pub fn tool_choice(mut self, c: ToolChoice) -> Self {
        self.tool_choice = Some(c);
        self
    }

    /// Set top-p.
    pub fn top_p(mut self, p: f32) -> Self {
        self.top_p = Some(p);
        self
    }

    /// Set the seed.
    pub fn seed(mut self, s: i64) -> Self {
        self.seed = Some(s);
        self
    }

    /// Set the reasoning effort.
    pub fn reasoning_effort(mut self, e: impl Into<String>) -> Self {
        self.reasoning_effort = Some(e.into());
        self
    }

    /// Set the thinking budget.
    pub fn thinking_budget_tokens(mut self, n: u32) -> Self {
        self.thinking_budget_tokens = Some(n);
        self
    }

    /// Set one provider-specific extra field.
    pub fn extra_field(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.get_or_insert_with(Map::new).insert(key.into(), value);
        self
    }

    /// True when no field is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Check value ranges, with the same rules as the Python SDK.
    pub fn validate(&self) -> Result<()> {
        if let Some(t) = self.temperature {
            if !(t.is_finite() && t >= 0.0) {
                return Err(NexuraError::validation(format!("temperature must be a number >= 0, got {t}")));
            }
        }
        if self.max_tokens == Some(0) {
            return Err(NexuraError::validation("max_tokens must be an integer >= 1, got 0"));
        }
        if let Some(stops) = &self.stop_sequences {
            if stops.iter().any(|s| s.is_empty()) {
                return Err(NexuraError::validation("stop_sequences must contain non-empty strings"));
            }
        }
        if let Some(ToolChoice::Tool(name)) = &self.tool_choice {
            if name.trim().is_empty() {
                return Err(NexuraError::validation("tool_choice must be 'auto', 'required', 'none' or a tool name"));
            }
        }
        check_range("top_p", self.top_p, 0.0, 1.0)?;
        check_range("presence_penalty", self.presence_penalty, -2.0, 2.0)?;
        check_range("frequency_penalty", self.frequency_penalty, -2.0, 2.0)?;
        if let Some(e) = &self.reasoning_effort {
            if !REASONING_EFFORTS.contains(&e.as_str()) {
                return Err(NexuraError::validation(format!(
                    "reasoning_effort must be one of {}, got {e:?}",
                    REASONING_EFFORTS.join(", ")
                )));
            }
        }
        Ok(())
    }

    /// These settings with every field set in `over` taking precedence (`extra` maps are merged,
    /// `over`'s keys winning).
    pub fn merged(&self, over: Option<&ModelSettings>) -> ModelSettings {
        let Some(o) = over else { return self.clone() };
        let extra = match (&self.extra, &o.extra) {
            (Some(a), Some(b)) => {
                let mut m = a.clone();
                m.extend(b.clone());
                Some(m)
            }
            (a, b) => b.clone().or_else(|| a.clone()),
        };
        ModelSettings {
            temperature: o.temperature.or(self.temperature),
            max_tokens: o.max_tokens.or(self.max_tokens),
            stop_sequences: o.stop_sequences.clone().or_else(|| self.stop_sequences.clone()),
            tool_choice: o.tool_choice.clone().or_else(|| self.tool_choice.clone()),
            top_p: o.top_p.or(self.top_p),
            top_k: o.top_k.or(self.top_k),
            seed: o.seed.or(self.seed),
            presence_penalty: o.presence_penalty.or(self.presence_penalty),
            frequency_penalty: o.frequency_penalty.or(self.frequency_penalty),
            reasoning_effort: o.reasoning_effort.clone().or_else(|| self.reasoning_effort.clone()),
            thinking_budget_tokens: o.thinking_budget_tokens.or(self.thinking_budget_tokens),
            extra,
        }
    }

    /// Validate, then write every field these settings set onto `request`, replacing what the
    /// request had. Fields left `None` keep the request's value; `extra` keys are merged into the
    /// request's `extra` with these settings winning.
    pub fn apply_to(&self, request: &mut GenerationRequest) -> Result<()> {
        self.validate()?;
        if let Some(v) = self.temperature {
            request.temperature = Some(v);
        }
        if let Some(v) = self.max_tokens {
            request.max_tokens = Some(v);
        }
        if let Some(v) = &self.stop_sequences {
            request.stop_sequences = v.clone();
        }
        if let Some(v) = &self.tool_choice {
            request.tool_choice = Some(v.clone());
        }
        if let Some(v) = self.top_p {
            request.top_p = Some(v);
        }
        if let Some(v) = self.top_k {
            request.top_k = Some(v);
        }
        if let Some(v) = self.seed {
            request.seed = Some(v);
        }
        if let Some(v) = self.presence_penalty {
            request.presence_penalty = Some(v);
        }
        if let Some(v) = self.frequency_penalty {
            request.frequency_penalty = Some(v);
        }
        if let Some(v) = &self.reasoning_effort {
            request.reasoning_effort = Some(v.clone());
        }
        if let Some(v) = self.thinking_budget_tokens {
            request.thinking_budget_tokens = Some(v);
        }
        if let Some(extra) = &self.extra {
            request.extra.get_or_insert_with(Map::new).extend(extra.clone());
        }
        Ok(())
    }

    /// Validate, then fill only the fields the request leaves unset (the request wins).
    pub fn apply_defaults_to(&self, request: &mut GenerationRequest) -> Result<()> {
        let mut filled = ModelSettings::from_request(request);
        filled = self.merged(Some(&filled));
        filled.apply_to(request)
    }

    /// The generation settings a request carries.
    pub fn from_request(request: &GenerationRequest) -> ModelSettings {
        ModelSettings {
            temperature: request.temperature,
            max_tokens: request.max_tokens,
            stop_sequences: (!request.stop_sequences.is_empty()).then(|| request.stop_sequences.clone()),
            tool_choice: request.tool_choice.clone(),
            top_p: request.top_p,
            top_k: request.top_k,
            seed: request.seed,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            reasoning_effort: request.reasoning_effort.clone(),
            thinking_budget_tokens: request.thinking_budget_tokens,
            extra: request.extra.clone(),
        }
    }
}

/// Apply `settings` onto `request` (see [`ModelSettings::apply_to`]) and return it.
pub fn apply_model_settings(mut request: GenerationRequest, settings: &ModelSettings) -> Result<GenerationRequest> {
    settings.apply_to(&mut request)?;
    Ok(request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::Message;
    use serde_json::json;

    fn req() -> GenerationRequest {
        GenerationRequest::new(vec![Message::user("hi")])
    }

    #[test]
    fn apply_sets_only_given_fields() {
        let mut r = req();
        r.seed = Some(7);
        r.temperature = Some(0.9);
        let s = ModelSettings::new().temperature(0.2).max_tokens(100).stop_sequences(["END"]).tool_choice(ToolChoice::Required).top_p(0.5).reasoning_effort("high").thinking_budget_tokens(2048);
        s.apply_to(&mut r).unwrap();
        assert_eq!(r.temperature, Some(0.2));
        assert_eq!(r.max_tokens, Some(100));
        assert_eq!(r.stop_sequences, vec!["END".to_string()]);
        assert_eq!(r.tool_choice, Some(ToolChoice::Required));
        assert_eq!(r.top_p, Some(0.5));
        assert_eq!(r.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(r.thinking_budget_tokens, Some(2048));
        assert_eq!(r.seed, Some(7), "unset settings keep the request's value");
    }

    #[test]
    fn apply_defaults_does_not_override_request() {
        let mut r = req();
        r.temperature = Some(0.9);
        ModelSettings::new().temperature(0.1).max_tokens(50).apply_defaults_to(&mut r).unwrap();
        assert_eq!(r.temperature, Some(0.9));
        assert_eq!(r.max_tokens, Some(50));
    }

    #[test]
    fn free_function_wraps_apply() {
        let r = apply_model_settings(req(), &ModelSettings::new().seed(3)).unwrap();
        assert_eq!(r.seed, Some(3));
        assert!(apply_model_settings(req(), &ModelSettings::new().top_p(2.0)).is_err());
    }

    #[test]
    fn extra_is_merged_with_settings_winning() {
        let mut r = req();
        r.extra = Some(json!({"a": 1, "b": 2}).as_object().unwrap().clone());
        ModelSettings::new().extra_field("b", json!(20)).extra_field("c", json!(3)).apply_to(&mut r).unwrap();
        assert_eq!(Value::Object(r.extra.unwrap()), json!({"a": 1, "b": 20, "c": 3}));
    }

    #[test]
    fn validation_matches_python_rules() {
        assert!(ModelSettings::new().temperature(-0.1).validate().is_err());
        assert!(ModelSettings::new().temperature(0.0).validate().is_ok());
        assert!(ModelSettings::new().temperature(f32::NAN).validate().is_err());
        assert!(ModelSettings::new().max_tokens(0).validate().is_err());
        assert!(ModelSettings::new().stop_sequences(["ok", ""]).validate().is_err());
        assert!(ModelSettings::new().top_p(1.01).validate().is_err());
        assert!(ModelSettings::new().tool_choice(ToolChoice::Tool("  ".into())).validate().is_err());
        assert!(ModelSettings { presence_penalty: Some(-2.5), ..Default::default() }.validate().is_err());
        assert!(ModelSettings { frequency_penalty: Some(2.0), ..Default::default() }.validate().is_ok());
        assert!(ModelSettings::new().reasoning_effort("extreme").validate().is_err());
        assert!(ModelSettings::new().reasoning_effort("minimal").validate().is_ok());
        let mut r = req();
        assert!(ModelSettings::new().max_tokens(0).apply_to(&mut r).is_err());
        assert_eq!(r.max_tokens, None, "invalid settings change nothing");
    }

    #[test]
    fn merged_prefers_override_and_merges_extra() {
        let base = ModelSettings::new().temperature(0.1).max_tokens(10).extra_field("k", json!(1)).extra_field("j", json!(1));
        let over = ModelSettings::new().temperature(0.7).extra_field("k", json!(2));
        let m = base.merged(Some(&over));
        assert_eq!(m.temperature, Some(0.7));
        assert_eq!(m.max_tokens, Some(10));
        assert_eq!(Value::Object(m.extra.unwrap()), json!({"k": 2, "j": 1}));
        assert_eq!(base.merged(None), base);
        assert!(ModelSettings::new().is_empty());
        assert!(!base.is_empty());
    }

    #[test]
    fn serde_round_trip() {
        let s = ModelSettings::new().temperature(0.5).tool_choice(ToolChoice::Tool("search".into()));
        let back: ModelSettings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
        let from_partial: ModelSettings = serde_json::from_str(r#"{"max_tokens": 5}"#).unwrap();
        assert_eq!(from_partial.max_tokens, Some(5));
    }

    #[test]
    fn usage_limits_check() {
        let l = UsageLimits::new().request_limit(2).total_tokens_limit(100);
        assert!(l.check(2, &Usage::new(40, 60)).is_ok());
        assert!(matches!(l.check(3, &Usage::new(1, 1)), Err(NexuraError::UsageLimitExceeded(m)) if m.contains("request_limit")));
        assert!(matches!(l.check(1, &Usage::new(60, 41)), Err(NexuraError::UsageLimitExceeded(m)) if m.contains("total_tokens_limit")));
        // fail closed on unreported
        let e = l.check(1, &Usage::default()).unwrap_err();
        assert!(e.to_string().contains("usage not reported"));
        assert!(l.clone().allow_unknown_usage(true).check(1, &Usage::default()).is_ok());
        // unlimited never fails
        assert!(UsageLimits::new().check(1_000_000, &Usage::default()).is_ok());
        let io = UsageLimits::new().input_tokens_limit(5).output_tokens_limit(5);
        assert!(io.check(1, &Usage::new(5, 5)).is_ok());
        assert!(io.check(1, &Usage::new(5, 6)).is_err());
        assert_eq!(UsageLimits::new().request_limit(0).check(1, &Usage::default()).unwrap_err().code(), "USAGE_LIMIT_EXCEEDED");
    }
}
