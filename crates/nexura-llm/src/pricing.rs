//! Model price tables and cost estimation from [`Usage`].
//!
//! Prices are per one million tokens, in USD. Unknown stays unknown: a model without a price, or a
//! call without reported usage, yields `None` rather than zero. Internally money is integer
//! "units" of 1e-8 USD (the Python SDK's micro-precision) so sums and limit checks are exact.

use std::collections::BTreeMap;

use nexura_core::{NexuraError, Result, Usage};
use serde::{Deserialize, Serialize};

/// Integer money units per USD (1 unit = 1e-8 USD).
pub(crate) const UNITS_PER_USD: u128 = 100_000_000;
const TOKENS_PER_PRICE: u128 = 1_000_000;

/// How trustworthy a computed [`Cost`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostBasis {
    /// Prompt and completion tokens were both reported: the cost is what the price table implies.
    Reported,
    /// Only part of the usage was reported (for example prompt tokens only): the true cost is at least this.
    LowerBound,
    /// Only a total was reported: priced at the more expensive of the input and output rates, so the
    /// true cost is at most this.
    UpperBound,
}

/// A cost computed from usage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    /// Amount in USD.
    pub usd: f64,
    /// How the amount relates to the true cost.
    pub basis: CostBasis,
}

/// Prices for one model, per 1M tokens in USD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    /// Model id as passed to the provider, e.g. `gpt-4o`.
    pub model_id: String,
    /// Price of uncached prompt tokens.
    pub input_per_million: f64,
    /// Price of completion tokens.
    pub output_per_million: f64,
    /// Price of prompt tokens served from the provider's cache (defaults to the input price).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_per_million: Option<f64>,
    /// Price of prompt tokens written to a cache (defaults to the input price).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_million: Option<f64>,
    /// Price of reasoning tokens, when billed differently from other output (they are counted inside
    /// the completion tokens; without this field they are billed at the output price).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_per_million: Option<f64>,
    /// Flat fee per request.
    #[serde(default)]
    pub per_request: f64,
    /// Date the price took effect (informational).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_date: Option<String>,
    /// Where the number came from (informational).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

fn to_rate(price: f64) -> u128 {
    // Price per million tokens in units per million tokens; nonnegative and finite by validation.
    (price * UNITS_PER_USD as f64).round() as u128
}

/// `ceil(tokens * rate_units_per_million / 1e6)`.
pub(crate) fn token_cost(tokens: u64, rate: u128) -> u128 {
    (tokens as u128 * rate).div_ceil(TOKENS_PER_PRICE)
}

impl ModelPrice {
    /// A price with only input and output rates.
    pub fn new(model_id: impl Into<String>, input_per_million: f64, output_per_million: f64) -> Self {
        Self {
            model_id: model_id.into(),
            input_per_million,
            output_per_million,
            cached_input_per_million: None,
            cache_write_per_million: None,
            reasoning_per_million: None,
            per_request: 0.0,
            effective_date: None,
            source: None,
        }
    }

    /// Set the cached-input rate.
    pub fn with_cached_input(mut self, p: f64) -> Self {
        self.cached_input_per_million = Some(p);
        self
    }

    /// Set the cache-write rate.
    pub fn with_cache_write(mut self, p: f64) -> Self {
        self.cache_write_per_million = Some(p);
        self
    }

    /// Set the reasoning-token rate.
    pub fn with_reasoning(mut self, p: f64) -> Self {
        self.reasoning_per_million = Some(p);
        self
    }

    /// Set a flat per-request fee.
    pub fn with_per_request(mut self, p: f64) -> Self {
        self.per_request = p;
        self
    }

    /// Check that the id is set and every price is finite and nonnegative.
    pub fn validate(&self) -> Result<()> {
        if self.model_id.trim().is_empty() {
            return Err(NexuraError::validation("price entry needs a model_id"));
        }
        let fields = [
            ("input_per_million", Some(self.input_per_million)),
            ("output_per_million", Some(self.output_per_million)),
            ("cached_input_per_million", self.cached_input_per_million),
            ("cache_write_per_million", self.cache_write_per_million),
            ("reasoning_per_million", self.reasoning_per_million),
            ("per_request", Some(self.per_request)),
        ];
        for (name, v) in fields {
            if let Some(v) = v {
                if !v.is_finite() || v < 0.0 {
                    return Err(NexuraError::validation(format!("price for '{}': {name} must be a finite number >= 0", self.model_id)));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn input_rate(&self) -> u128 {
        to_rate(self.input_per_million)
    }

    pub(crate) fn output_rate(&self) -> u128 {
        to_rate(self.output_per_million)
    }

    pub(crate) fn per_request_units(&self) -> u128 {
        (self.per_request * UNITS_PER_USD as f64).ceil() as u128
    }

    /// Cost in integer units for `usage`, or `None` when the usage carries nothing to price.
    pub(crate) fn cost_units(&self, usage: &Usage) -> Option<(u128, CostBasis)> {
        if !usage.is_reported() {
            return None;
        }
        let input = self.input_rate();
        let output = self.output_rate();
        let cached_rate = self.cached_input_per_million.map(to_rate).unwrap_or(input);
        let write_rate = self.cache_write_per_million.map(to_rate).unwrap_or(input);
        let cached = usage.cached_prompt_tokens.or(usage.cache_read_input_tokens).unwrap_or(0);
        let written = usage.cache_creation_input_tokens.unwrap_or(0);
        let fee = self.per_request_units();

        // The prompt count includes cached reads and cache writes; each is priced at its own rate
        // and taken out of the uncached remainder so nothing is charged twice.
        let prompt_cost = |prompt: u64| {
            let w = written.min(prompt);
            let c = cached.min(prompt - w);
            let uncached = prompt - w - c;
            token_cost(uncached, input) + token_cost(c, cached_rate) + token_cost(w, write_rate)
        };
        let completion_cost = |completion: u64| match (self.reasoning_per_million, usage.reasoning_tokens) {
            (Some(rr), Some(r)) => {
                let r = r.min(completion);
                token_cost(completion - r, output) + token_cost(r, to_rate(rr))
            }
            _ => token_cost(completion, output),
        };

        match (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) {
            (Some(p), Some(c), _) => Some((prompt_cost(p) + completion_cost(c) + fee, CostBasis::Reported)),
            (Some(p), None, _) => Some((prompt_cost(p) + fee, CostBasis::LowerBound)),
            (None, Some(c), _) => Some((completion_cost(c) + fee, CostBasis::LowerBound)),
            (None, None, Some(t)) => Some((token_cost(t, input.max(output)) + fee, CostBasis::UpperBound)),
            (None, None, None) => None,
        }
    }
}

/// A versioned, operator-supplied table of model prices.
///
/// Lookups are by exact model id, tolerating a `provider:` prefix (`openai:gpt-4o` finds `gpt-4o`).
/// Load one from JSON with [`from_json_str`](Self::from_json_str) or start from
/// [`PriceTable::default_table`].
///
/// JSON shape:
/// `{"version": "...", "date": "...", "source": "...", "models": [{"model_id": "gpt-4o",
/// "input_per_million": 2.5, "output_per_million": 10.0, "cached_input_per_million": 1.25}]}`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriceTable {
    /// Table version label.
    pub version: String,
    /// Date the table was compiled.
    pub date: String,
    /// Provenance of the numbers.
    pub source: String,
    #[serde(default)]
    models: Vec<ModelPrice>,
    #[serde(skip)]
    index: BTreeMap<String, usize>,
}

impl Default for PriceTable {
    fn default() -> Self {
        Self::new("unversioned", "", "operator_config")
    }
}

impl PriceTable {
    /// An empty table.
    pub fn new(version: impl Into<String>, date: impl Into<String>, source: impl Into<String>) -> Self {
        Self { version: version.into(), date: date.into(), source: source.into(), models: Vec::new(), index: BTreeMap::new() }
    }

    /// The small reference table from the Python SDK's `create_operator_standard_pricing_table()`
    /// (version 2026-10-01, source `operator_reference_schedule_v1`): `gpt-4o`, `gpt-4o-mini`,
    /// `claude-3-5-sonnet`, `gemini-1.5-pro`, `gemini-1.5-flash` and `mock-model`. Real deployments
    /// should load their own table.
    pub fn default_table() -> Self {
        let src = "operator_reference_schedule_v1";
        let mut t = Self::new("2026-10-01", "2026-10-01", src);
        for (id, input, output) in [
            ("gpt-4o", 2.50, 10.00),
            ("gpt-4o-mini", 0.15, 0.60),
            ("claude-3-5-sonnet", 3.00, 15.00),
            ("gemini-1.5-pro", 1.25, 5.00),
            ("gemini-1.5-flash", 0.075, 0.30),
            ("mock-model", 1.00, 2.00),
        ] {
            let mut p = ModelPrice::new(id, input, output);
            p.effective_date = Some("2026-10-01".into());
            p.source = Some(src.into());
            t.insert(p).expect("static prices are valid");
        }
        t
    }

    /// Parse and validate a table from JSON.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let mut t: PriceTable = serde_json::from_str(json).map_err(|e| NexuraError::Config(format!("invalid price table JSON: {e}")))?;
        let models = std::mem::take(&mut t.models);
        for m in models {
            t.insert(m)?;
        }
        Ok(t)
    }

    /// Serialise to pretty JSON (round-trips through [`from_json_str`](Self::from_json_str)).
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("price table serialises")
    }

    /// Add or replace the price of a model (validated).
    pub fn insert(&mut self, price: ModelPrice) -> Result<()> {
        price.validate()?;
        if let Some(&i) = self.index.get(&price.model_id) {
            self.models[i] = price;
        } else {
            self.index.insert(price.model_id.clone(), self.models.len());
            self.models.push(price);
        }
        Ok(())
    }

    /// Price for `model_id`, if configured.
    pub fn get(&self, model_id: &str) -> Option<&ModelPrice> {
        let find = |id: &str| self.index.get(id).map(|&i| &self.models[i]);
        find(model_id).or_else(|| model_id.split_once(':').and_then(|(_, rest)| find(rest)))
    }

    /// All configured prices.
    pub fn models(&self) -> &[ModelPrice] {
        &self.models
    }

    /// Cost of one call. `None` if the model is unpriced or `usage` is missing or empty; the
    /// [`CostBasis`] says whether partial usage made it a bound.
    pub fn estimate_cost(&self, model_id: &str, usage: Option<&Usage>) -> Option<Cost> {
        let (units, basis) = self.get(model_id)?.cost_units(usage?)?;
        Some(Cost { usd: units as f64 / UNITS_PER_USD as f64, basis })
    }

    /// Cost in USD only when it is exactly known ([`CostBasis::Reported`]).
    pub fn exact_cost_usd(&self, model_id: &str, usage: Option<&Usage>) -> Option<f64> {
        self.estimate_cost(model_id, usage).filter(|c| c.basis == CostBasis::Reported).map(|c| c.usd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> PriceTable {
        let mut t = PriceTable::new("t", "2026-01-01", "test");
        t.insert(ModelPrice::new("m", 2.0, 10.0)).unwrap();
        t
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn basic_cost() {
        let c = table().estimate_cost("m", Some(&Usage::new(1_000_000, 500_000))).unwrap();
        assert!(close(c.usd, 2.0 + 5.0));
        assert_eq!(c.basis, CostBasis::Reported);
    }

    #[test]
    fn unknown_stays_unknown() {
        let t = table();
        assert!(t.estimate_cost("nope", Some(&Usage::new(1, 1))).is_none());
        assert!(t.estimate_cost("m", None).is_none());
        assert!(t.estimate_cost("m", Some(&Usage::default())).is_none());
        assert!(t.exact_cost_usd("m", Some(&Usage { prompt_tokens: Some(5), ..Default::default() })).is_none());
    }

    #[test]
    fn partial_usage_is_a_bound_not_a_guess() {
        let t = table();
        let lb = t.estimate_cost("m", Some(&Usage { prompt_tokens: Some(1_000_000), ..Default::default() })).unwrap();
        assert_eq!(lb.basis, CostBasis::LowerBound);
        assert!(close(lb.usd, 2.0));
        let ub = t.estimate_cost("m", Some(&Usage { total_tokens: Some(1_000_000), ..Default::default() })).unwrap();
        assert_eq!(ub.basis, CostBasis::UpperBound);
        assert!(close(ub.usd, 10.0), "priced at the higher of input/output");
    }

    #[test]
    fn cached_and_cache_write_tokens() {
        let mut t = PriceTable::default();
        t.insert(ModelPrice::new("m", 4.0, 8.0).with_cached_input(1.0).with_cache_write(5.0)).unwrap();
        let u = Usage {
            prompt_tokens: Some(1_000_000),
            completion_tokens: Some(0),
            cached_prompt_tokens: Some(400_000),
            cache_creation_input_tokens: Some(100_000),
            ..Default::default()
        };
        // uncached 500k*4 + cached 400k*1 + written 100k*5 = 2.0 + 0.4 + 0.5
        assert!(close(t.estimate_cost("m", Some(&u)).unwrap().usd, 2.9));
        // cache_read_input_tokens works as an alias when cached_prompt_tokens is absent
        let u2 = Usage { prompt_tokens: Some(1_000_000), completion_tokens: Some(0), cache_read_input_tokens: Some(1_000_000), ..Default::default() };
        assert!(close(t.estimate_cost("m", Some(&u2)).unwrap().usd, 1.0));
    }

    #[test]
    fn cached_without_cached_rate_uses_input_rate() {
        let t = table();
        let u = Usage { prompt_tokens: Some(1_000_000), completion_tokens: Some(0), cached_prompt_tokens: Some(1_000_000), ..Default::default() };
        assert!(close(t.estimate_cost("m", Some(&u)).unwrap().usd, 2.0));
    }

    #[test]
    fn reasoning_tokens_billed_separately_when_priced() {
        let mut t = PriceTable::default();
        t.insert(ModelPrice::new("r", 1.0, 4.0).with_reasoning(6.0)).unwrap();
        let u = Usage { prompt_tokens: Some(0), completion_tokens: Some(1_000_000), reasoning_tokens: Some(250_000), ..Default::default() };
        assert!(close(t.estimate_cost("r", Some(&u)).unwrap().usd, 0.75 * 4.0 + 0.25 * 6.0));
        // Not priced separately: all output at the output rate.
        let t2 = table();
        assert!(close(t2.estimate_cost("m", Some(&u)).unwrap().usd, 10.0));
    }

    #[test]
    fn per_request_fee_and_ceiling_rounding() {
        let mut t = PriceTable::default();
        t.insert(ModelPrice::new("m", 1.0, 1.0).with_per_request(0.01)).unwrap();
        assert!(close(t.estimate_cost("m", Some(&Usage::new(0, 0))).unwrap().usd, 0.01));
        // 1 token at $1/M = 1e-6 USD = 100 units exactly; 1 token at $0.075/M = 7.5 units -> ceil 8
        let mut t = PriceTable::default();
        t.insert(ModelPrice::new("g", 0.075, 0.075)).unwrap();
        let c = t.estimate_cost("g", Some(&Usage::new(1, 0))).unwrap();
        assert!(close(c.usd, 8e-8));
    }

    #[test]
    fn provider_prefix_is_tolerated() {
        let t = PriceTable::default_table();
        assert!(t.get("openai:gpt-4o").is_some());
        assert!(t.get("gpt-4o").is_some());
        assert!(t.get("gpt-5").is_none());
    }

    #[test]
    fn default_table_matches_python_reference() {
        let t = PriceTable::default_table();
        assert_eq!(t.version, "2026-10-01");
        assert_eq!(t.models().len(), 6);
        let p = t.get("gpt-4o-mini").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (0.15, 0.60));
        let p = t.get("gemini-1.5-flash").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (0.075, 0.30));
        let p = t.get("claude-3-5-sonnet").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (3.0, 15.0));
        let p = t.get("gemini-1.5-pro").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (1.25, 5.0));
        let p = t.get("gpt-4o").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (2.5, 10.0));
        let p = t.get("mock-model").unwrap();
        assert_eq!((p.input_per_million, p.output_per_million), (1.0, 2.0));
    }

    #[test]
    fn json_round_trip_and_validation() {
        let json = r#"{"version":"v1","date":"2026-02-02","source":"ops","models":[
            {"model_id":"a","input_per_million":1.5,"output_per_million":3,"cached_input_per_million":0.5},
            {"model_id":"b","input_per_million":0,"output_per_million":0,"per_request":0.002}]}"#;
        let t = PriceTable::from_json_str(json).unwrap();
        assert_eq!(t.models().len(), 2);
        assert_eq!(t.get("a").unwrap().cached_input_per_million, Some(0.5));
        let again = PriceTable::from_json_str(&t.to_json()).unwrap();
        assert_eq!(again, t);

        assert!(PriceTable::from_json_str("{").is_err());
        let bad = r#"{"version":"v","date":"d","source":"s","models":[{"model_id":"x","input_per_million":-1,"output_per_million":1}]}"#;
        assert!(PriceTable::from_json_str(bad).is_err());
        let nan = ModelPrice::new("x", f64::NAN, 1.0);
        assert!(nan.validate().is_err());
        assert!(ModelPrice::new(" ", 1.0, 1.0).validate().is_err());
    }

    #[test]
    fn insert_replaces() {
        let mut t = table();
        t.insert(ModelPrice::new("m", 1.0, 1.0)).unwrap();
        assert_eq!(t.models().len(), 1);
        assert_eq!(t.get("m").unwrap().input_per_million, 1.0);
    }
}
