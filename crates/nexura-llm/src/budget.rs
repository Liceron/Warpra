//! [`SharedBudget`]: reserve-before-dispatch admission control implementing [`nexura_core::Budget`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Budget, NexuraError, ReservationId, Result, Usage};
use parking_lot::Mutex;

use crate::ledger::{UsageLedger, UsageRecord};
use crate::pricing::{token_cost, CostBasis, PriceTable, UNITS_PER_USD};
use crate::util::usage_tokens;

const SETTLED_MEMORY: usize = 4096;

/// What happens to a reservation when a call fails or is cancelled after dispatch.
///
/// The core `Budget::settle` carries only a `failed` flag, so the Python distinction between a
/// cancel *before* dispatch (always released) and *after* dispatch (conservatively charged) cannot
/// be expressed per call; this policy picks one behaviour for the whole budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FailurePolicy {
    /// Release the reservation. If the call reported usage before failing (a partially consumed
    /// stream), that usage is still charged, priced if possible and at the reserved estimate if not.
    /// Failed attempts that billed nothing (5xx, 429, timeouts that never started) cost nothing,
    /// so retries do not drain the budget.
    #[default]
    Release,
    /// The Python in-flight-cancellation rule: keep `max(actual, unreported fallback, reserved
    /// estimate)`. Safest against calls that were billed although the client saw a failure.
    RetainEstimate,
}

/// Limits of one budget scope. `None` means unlimited.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BudgetLimits {
    /// Maximum committed plus reserved spend in USD.
    pub max_cost_usd: Option<f64>,
    /// Maximum committed plus reserved tokens.
    pub max_tokens: Option<u64>,
}

impl BudgetLimits {
    /// Limit spend.
    pub fn cost(max_cost_usd: f64) -> Self {
        Self { max_cost_usd: Some(max_cost_usd), max_tokens: None }
    }

    /// Limit tokens.
    pub fn tokens(max_tokens: u64) -> Self {
        Self { max_cost_usd: None, max_tokens: Some(max_tokens) }
    }

    /// Also limit tokens.
    pub fn and_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Also limit spend.
    pub fn and_cost(mut self, max_cost_usd: f64) -> Self {
        self.max_cost_usd = Some(max_cost_usd);
        self
    }
}

/// Live accounting of one budget scope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetStatus {
    /// Cost of settled calls in USD.
    pub committed_cost_usd: f64,
    /// Cost held by in-flight reservations in USD.
    pub reserved_cost_usd: f64,
    /// Settled plus reserved cost.
    pub effective_cost_usd: f64,
    /// Tokens of settled calls.
    pub committed_tokens: u64,
    /// Tokens held by in-flight reservations.
    pub reserved_tokens: u64,
    /// USD left under the cost limit, if one is set.
    pub remaining_cost_usd: Option<f64>,
    /// Tokens left under the token limit, if one is set.
    pub remaining_tokens: Option<u64>,
    /// True when a limit is reached.
    pub is_exhausted: bool,
}

/// Builder for [`SharedBudget`].
pub struct SharedBudgetBuilder {
    limits: BudgetLimits,
    prices: Option<Arc<PriceTable>>,
    deny_unknown_pricing: bool,
    unreported_tokens: u64,
    unreported_cost_usd: f64,
    failure_policy: FailurePolicy,
    ledger: Option<Arc<UsageLedger>>,
    name: Option<String>,
}

impl SharedBudgetBuilder {
    /// Set the limits of the root scope.
    pub fn limits(mut self, limits: BudgetLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Limit spend in USD.
    pub fn max_cost_usd(mut self, usd: f64) -> Self {
        self.limits.max_cost_usd = Some(usd);
        self
    }

    /// Limit tokens.
    pub fn max_tokens(mut self, tokens: u64) -> Self {
        self.limits.max_tokens = Some(tokens);
        self
    }

    /// Price table used to convert usage to cost (default: [`PriceTable::default_table`]).
    pub fn prices(mut self, prices: Arc<PriceTable>) -> Self {
        self.prices = Some(prices);
        self
    }

    /// Refuse calls to models without a price while a cost limit applies (default true: a spend
    /// cap cannot be enforced against an unpriced model).
    pub fn deny_unknown_pricing(mut self, deny: bool) -> Self {
        self.deny_unknown_pricing = deny;
        self
    }

    /// Tokens charged when a priced call reports no usable usage (default 1000).
    pub fn conservative_unreported_tokens(mut self, n: u64) -> Self {
        self.unreported_tokens = n;
        self
    }

    /// Cost charged for unpriced models or unreported usage (default 0.05 USD).
    pub fn conservative_unreported_cost_usd(mut self, usd: f64) -> Self {
        self.unreported_cost_usd = usd;
        self
    }

    /// Behaviour on failed or cancelled calls (default [`FailurePolicy::Release`]).
    pub fn failure_policy(mut self, p: FailurePolicy) -> Self {
        self.failure_policy = p;
        self
    }

    /// Record every settled call into `ledger`.
    pub fn ledger(mut self, ledger: Arc<UsageLedger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Name of the root scope, used as the run id in ledger records and in error messages.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Validate and build.
    pub fn build(self) -> Result<Arc<SharedBudget>> {
        validate_limits(&self.limits)?;
        if !self.unreported_cost_usd.is_finite() || self.unreported_cost_usd < 0.0 {
            return Err(NexuraError::validation("conservative_unreported_cost_usd must be >= 0"));
        }
        let cfg = Arc::new(Config {
            prices: self.prices.unwrap_or_else(|| Arc::new(PriceTable::default_table())),
            deny_unknown_pricing: self.deny_unknown_pricing,
            unreported_tokens: self.unreported_tokens,
            unreported_units: usd_to_units_ceil(self.unreported_cost_usd),
            failure_policy: self.failure_policy,
            ledger: self.ledger,
        });
        let root = Scope::new(self.name, &self.limits);
        let inner = Arc::new(Mutex::new(Inner {
            scopes: vec![root],
            reservations: HashMap::new(),
            settled: HashSet::new(),
            settled_order: VecDeque::new(),
        }));
        Ok(Arc::new(SharedBudget { cfg, inner, chain: vec![0] }))
    }
}

fn validate_limits(l: &BudgetLimits) -> Result<()> {
    if let Some(c) = l.max_cost_usd {
        if !c.is_finite() || c < 0.0 {
            return Err(NexuraError::validation("max_cost_usd must be a finite number >= 0"));
        }
    }
    Ok(())
}

fn usd_to_units_ceil(usd: f64) -> u128 {
    (usd * UNITS_PER_USD as f64 - 1e-6).ceil().max(0.0) as u128
}

fn units_to_usd(units: u128) -> f64 {
    units as f64 / UNITS_PER_USD as f64
}

struct Config {
    prices: Arc<PriceTable>,
    deny_unknown_pricing: bool,
    unreported_tokens: u64,
    unreported_units: u128,
    failure_policy: FailurePolicy,
    ledger: Option<Arc<UsageLedger>>,
}

struct Scope {
    name: Option<String>,
    max_cost_units: Option<u128>,
    max_tokens: Option<u64>,
    committed_units: u128,
    committed_tokens: u64,
    reserved_units: u128,
    reserved_tokens: u64,
}

impl Scope {
    fn new(name: Option<String>, l: &BudgetLimits) -> Self {
        Self {
            name,
            max_cost_units: l.max_cost_usd.map(usd_to_units_ceil),
            max_tokens: l.max_tokens,
            committed_units: 0,
            committed_tokens: 0,
            reserved_units: 0,
            reserved_tokens: 0,
        }
    }

    fn label(&self, idx: usize) -> String {
        self.name.clone().unwrap_or_else(|| format!("scope#{idx}"))
    }
}

struct Reservation {
    chain: Vec<usize>,
    model_id: String,
    est_units: u128,
    est_tokens: u64,
}

struct Inner {
    scopes: Vec<Scope>,
    reservations: HashMap<String, Reservation>,
    settled: HashSet<String>,
    settled_order: VecDeque<String>,
}

/// A shared, hierarchical spend and token budget with reserve-before-dispatch admission.
///
/// Implements [`Budget`], so putting an `Arc<SharedBudget>` into `ExecutionContext::budget` makes
/// [`crate::BudgetedModel`] enforce it. Semantics follow the Python `RunBudget` / `UsageLedger`:
///
/// * **admit** reserves an estimated cost (half the estimated tokens at the input price, half at the
///   output price, plus any per-request fee) and the estimated tokens in this scope and every
///   ancestor, atomically; if committed + reserved + estimate would exceed a limit anywhere the call
///   is refused with [`NexuraError::BudgetExceeded`] and nothing is reserved. Under a cost limit an
///   unpriced model is refused (`deny_unknown_pricing`).
/// * **settle** replaces the reservation with the actual charge: priced usage when the provider
///   reported complete prompt and completion counts, otherwise `max(estimate, whatever was
///   reported)` so unknown usage is never treated as free. Settling twice is harmless.
/// * **failed** settlements follow the [`FailurePolicy`].
///
/// Child scopes ([`child`](Self::child)) share one lock with their ancestors, so concurrent callers
/// cannot jointly overspend any level. Money is tracked in integer 1e-8 USD units with ceiling
/// rounding. Reservations never expire (the Python 300 s timeout bookkeeping is not ported).
pub struct SharedBudget {
    cfg: Arc<Config>,
    inner: Arc<Mutex<Inner>>,
    /// This scope first, then its ancestors up to the root.
    chain: Vec<usize>,
}

impl SharedBudget {
    /// Start building a root budget.
    pub fn builder() -> SharedBudgetBuilder {
        SharedBudgetBuilder {
            limits: BudgetLimits::default(),
            prices: None,
            deny_unknown_pricing: true,
            unreported_tokens: 1000,
            unreported_cost_usd: 0.05,
            failure_policy: FailurePolicy::Release,
            ledger: None,
            name: None,
        }
    }

    /// A budget with the given limits and every other setting at its default.
    pub fn with_limits(limits: BudgetLimits) -> Result<Arc<Self>> {
        Self::builder().limits(limits).build()
    }

    /// Create a child scope: calls admitted through it must also fit every ancestor's limits, and
    /// its settled spend counts toward them.
    pub fn child(&self, limits: BudgetLimits, name: impl Into<String>) -> Result<Arc<SharedBudget>> {
        validate_limits(&limits)?;
        let mut g = self.inner.lock();
        let idx = g.scopes.len();
        g.scopes.push(Scope::new(Some(name.into()), &limits));
        let mut chain = vec![idx];
        chain.extend(&self.chain);
        Ok(Arc::new(SharedBudget { cfg: self.cfg.clone(), inner: self.inner.clone(), chain }))
    }

    /// Live accounting of this scope (children's spend included).
    pub fn status(&self) -> BudgetStatus {
        let g = self.inner.lock();
        let s = &g.scopes[self.chain[0]];
        let effective = s.committed_units + s.reserved_units;
        let tokens = s.committed_tokens + s.reserved_tokens;
        let exhausted = s.max_cost_units.is_some_and(|m| effective >= m) || s.max_tokens.is_some_and(|m| tokens >= m);
        BudgetStatus {
            committed_cost_usd: units_to_usd(s.committed_units),
            reserved_cost_usd: units_to_usd(s.reserved_units),
            effective_cost_usd: units_to_usd(effective),
            committed_tokens: s.committed_tokens,
            reserved_tokens: s.reserved_tokens,
            remaining_cost_usd: s.max_cost_units.map(|m| units_to_usd(m.saturating_sub(effective))),
            remaining_tokens: s.max_tokens.map(|m| m.saturating_sub(tokens)),
            is_exhausted: exhausted,
        }
    }

    /// Number of reservations currently held (across the whole tree).
    pub fn open_reservations(&self) -> usize {
        self.inner.lock().reservations.len()
    }

    /// Release a reservation without charging anything (the call was never dispatched).
    pub fn release(&self, reservation: &ReservationId) -> Result<()> {
        let mut g = self.inner.lock();
        let Some(res) = g.reservations.remove(&reservation.0) else {
            return if g.settled.contains(&reservation.0) { Ok(()) } else { Err(not_found(&reservation.0)) };
        };
        unreserve(&mut g, &res);
        remember(&mut g, reservation.0.clone());
        Ok(())
    }

    fn has_cost_cap(&self, g: &Inner) -> bool {
        self.chain.iter().any(|&i| g.scopes[i].max_cost_units.is_some())
    }
}

fn not_found(id: &str) -> NexuraError {
    NexuraError::NotFound(format!("budget reservation '{id}' was not found or was never granted"))
}

fn unreserve(g: &mut Inner, res: &Reservation) {
    for &i in &res.chain {
        let s = &mut g.scopes[i];
        s.reserved_units = s.reserved_units.saturating_sub(res.est_units);
        s.reserved_tokens = s.reserved_tokens.saturating_sub(res.est_tokens);
    }
}

fn remember(g: &mut Inner, id: String) {
    if g.settled.insert(id.clone()) {
        g.settled_order.push_back(id);
        if g.settled_order.len() > SETTLED_MEMORY {
            if let Some(old) = g.settled_order.pop_front() {
                g.settled.remove(&old);
            }
        }
    }
}

fn refused(msg: impl std::fmt::Display) -> NexuraError {
    NexuraError::BudgetExceeded(msg.to_string())
}

/// Is the usage complete enough to bill exactly (Python's `complete` test)?
fn is_complete(u: &Usage) -> bool {
    match (u.prompt_tokens, u.completion_tokens) {
        (Some(p), Some(c)) => {
            u.is_complete && p + c > 0 && u.total_tokens.is_none_or(|t| t > 0 && t >= p + c)
        }
        _ => false,
    }
}

#[async_trait]
impl Budget for SharedBudget {
    async fn admit(&self, model_id: &str, estimated_tokens: u64, operation: &str) -> Result<ReservationId> {
        if model_id.is_empty() || estimated_tokens == 0 {
            return Err(refused("Budget admission refused: model or token estimate is unavailable."));
        }
        let price = self.cfg.prices.get(model_id);
        let est_units = match price {
            Some(p) => {
                let half = estimated_tokens / 2;
                token_cost(half, p.input_rate()) + token_cost(estimated_tokens - half, p.output_rate()) + p.per_request_units()
            }
            None => self.cfg.unreported_units,
        };
        let mut g = self.inner.lock();
        if price.is_none() && self.cfg.deny_unknown_pricing && self.has_cost_cap(&g) {
            return Err(refused(format!("Unknown pricing for model '{model_id}' denied admission under a monetary cap")));
        }
        for &i in &self.chain {
            let s = &g.scopes[i];
            if let Some(max) = s.max_cost_units {
                let projected = s.committed_units + s.reserved_units + est_units;
                if projected > max {
                    return Err(refused(format!(
                        "cost limit exceeded for '{}' ({operation} on '{model_id}'): projected ${:.8} > ${:.8}",
                        s.label(i),
                        units_to_usd(projected),
                        units_to_usd(max)
                    )));
                }
            }
            if let Some(max) = s.max_tokens {
                let projected = s.committed_tokens + s.reserved_tokens + estimated_tokens;
                if projected > max {
                    return Err(refused(format!(
                        "token limit exceeded for '{}' ({operation} on '{model_id}'): projected {projected} > {max}",
                        s.label(i)
                    )));
                }
            }
        }
        for &i in &self.chain {
            let s = &mut g.scopes[i];
            s.reserved_units += est_units;
            s.reserved_tokens += estimated_tokens;
        }
        let id = format!("res_{}", uuid::Uuid::new_v4().simple());
        g.reservations.insert(
            id.clone(),
            Reservation { chain: self.chain.clone(), model_id: model_id.to_string(), est_units, est_tokens: estimated_tokens },
        );
        Ok(ReservationId(id))
    }

    async fn settle(&self, reservation: ReservationId, model_id: &str, usage: Option<&Usage>, failed: bool) -> Result<()> {
        let (units, tokens, exact_cost, record_model, run_name);
        {
            let mut g = self.inner.lock();
            let Some(res) = g.reservations.remove(&reservation.0) else {
                return if g.settled.contains(&reservation.0) { Ok(()) } else { Err(not_found(&reservation.0)) };
            };
            let price = self.cfg.prices.get(&res.model_id);
            let priced = price.and_then(|p| usage.and_then(|u| p.cost_units(u)));
            let observed_tokens = usage.map(|u| usage_tokens(Some(u)).max(u.prompt_tokens.unwrap_or(0) + u.completion_tokens.unwrap_or(0))).unwrap_or(0);
            let fallback_tokens = if price.is_some() { self.cfg.unreported_tokens } else { 0 };
            let fallback_units = self.cfg.unreported_units;

            let (u, t) = if failed {
                let reported = usage.is_some_and(Usage::is_reported);
                match self.cfg.failure_policy {
                    FailurePolicy::Release if !reported => (0, 0),
                    FailurePolicy::Release => (priced.map_or(res.est_units, |p| p.0), observed_tokens),
                    FailurePolicy::RetainEstimate => (
                        priced.map_or(0, |p| p.0).max(fallback_units).max(res.est_units),
                        observed_tokens.max(res.est_tokens).max(fallback_tokens),
                    ),
                }
            } else if usage.is_some_and(is_complete) {
                let usage = usage.expect("complete implies present");
                (
                    priced.map_or(fallback_units, |p| p.0),
                    usage.total_tokens.unwrap_or(usage.prompt_tokens.unwrap_or(0) + usage.completion_tokens.unwrap_or(0)),
                )
            } else {
                (
                    priced.map_or(fallback_units, |p| p.0).max(res.est_units),
                    res.est_tokens.max(fallback_tokens).max(observed_tokens),
                )
            };
            units = u;
            tokens = t;
            exact_cost = priced.filter(|p| p.1 == CostBasis::Reported && (usage.is_some_and(is_complete) || failed)).map(|p| units_to_usd(p.0));
            record_model = if res.model_id.is_empty() { model_id.to_string() } else { res.model_id.clone() };
            run_name = g.scopes[res.chain[0]].name.clone();

            unreserve(&mut g, &res);
            for &i in &res.chain {
                let s = &mut g.scopes[i];
                s.committed_units += units;
                s.committed_tokens += tokens;
            }
            remember(&mut g, reservation.0.clone());
        }
        if let Some(ledger) = &self.cfg.ledger {
            let mut rec = UsageRecord::new(record_model, usage.cloned());
            rec.run_id = run_name;
            rec.failed = failed;
            rec.cost_usd = exact_cost;
            ledger.record(rec);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(p: u64, c: u64) -> Usage {
        Usage::new(p, c)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    // mock-model: $1/M input, $2/M output.
    const M: &str = "mock-model";

    #[tokio::test]
    async fn refuses_when_tokens_would_exceed_and_frees_headroom_on_settle() {
        let b = SharedBudget::with_limits(BudgetLimits::tokens(1000)).unwrap();
        let r1 = b.admit(M, 600, "generate").await.unwrap();
        let err = b.admit(M, 600, "generate").await.unwrap_err();
        assert!(matches!(&err, NexuraError::BudgetExceeded(m) if m.contains("token limit exceeded")), "{err}");
        assert_eq!(b.open_reservations(), 1, "a refusal reserves nothing");
        b.settle(r1, M, Some(&usage(100, 50)), false).await.unwrap();
        assert_eq!(b.status().committed_tokens, 150);
        b.admit(M, 600, "generate").await.unwrap();
        assert_eq!(b.status().reserved_tokens, 600);
    }

    #[tokio::test]
    async fn refuses_when_cost_would_exceed() {
        let b = SharedBudget::with_limits(BudgetLimits::cost(0.001)).unwrap();
        // 1000 est tokens = 500*$1/M + 500*$2/M = $0.0015 > $0.001
        let err = b.admit(M, 1000, "generate").await.unwrap_err();
        assert!(matches!(&err, NexuraError::BudgetExceeded(m) if m.contains("cost limit exceeded")), "{err}");
        assert_eq!(err.code(), "BUDGET_EXCEEDED");
        // 500 est tokens = $0.00075 fits
        b.admit(M, 500, "generate").await.unwrap();
        assert!(close(b.status().reserved_cost_usd, 0.00075));
        // a second one would project $0.0015
        assert!(b.admit(M, 500, "generate").await.is_err());
    }

    #[tokio::test]
    async fn settle_charges_actual_cost_not_estimate() {
        let b = SharedBudget::with_limits(BudgetLimits::cost(1.0)).unwrap();
        let r = b.admit(M, 2000, "generate").await.unwrap();
        b.settle(r, M, Some(&usage(100, 50)), false).await.unwrap();
        let s = b.status();
        assert!(close(s.committed_cost_usd, 0.0002), "{s:?}"); // 100*1 + 50*2 = 200 / 1e6
        assert_eq!(s.reserved_cost_usd, 0.0);
        assert_eq!(s.committed_tokens, 150);
        assert!(close(s.remaining_cost_usd.unwrap(), 1.0 - 0.0002));
        assert!(!s.is_exhausted);
    }

    #[tokio::test]
    async fn failed_call_without_usage_is_released() {
        let b = SharedBudget::with_limits(BudgetLimits::cost(1.0).and_tokens(10_000)).unwrap();
        let r = b.admit(M, 2000, "generate").await.unwrap();
        b.settle(r, M, None, true).await.unwrap();
        let s = b.status();
        assert_eq!((s.committed_cost_usd, s.reserved_cost_usd, s.committed_tokens, s.reserved_tokens), (0.0, 0.0, 0, 0));
        assert_eq!(b.open_reservations(), 0);
    }

    #[tokio::test]
    async fn failed_stream_with_partial_usage_charges_what_was_used() {
        let b = SharedBudget::with_limits(BudgetLimits::cost(1.0)).unwrap();
        let r = b.admit(M, 2000, "stream").await.unwrap();
        b.settle(r, M, Some(&usage(100, 10)), true).await.unwrap();
        let s = b.status();
        assert!(close(s.committed_cost_usd, 0.00012), "{s:?}");
        assert_eq!(s.committed_tokens, 110);
    }

    #[tokio::test]
    async fn retain_estimate_policy_keeps_conservative_charge() {
        let b = SharedBudget::builder().max_cost_usd(1.0).failure_policy(FailurePolicy::RetainEstimate).build().unwrap();
        let r = b.admit(M, 2000, "generate").await.unwrap();
        b.settle(r, M, None, true).await.unwrap();
        let s = b.status();
        // max(fallback $0.05, estimate $0.003) = $0.05; tokens max(est 2000, 1000)
        assert!(close(s.committed_cost_usd, 0.05), "{s:?}");
        assert_eq!(s.committed_tokens, 2000);
    }

    #[tokio::test]
    async fn unreported_or_partial_usage_retains_the_estimate() {
        let b = SharedBudget::with_limits(BudgetLimits::cost(10.0)).unwrap();
        let r = b.admit(M, 4000, "generate").await.unwrap();
        b.settle(r, M, None, false).await.unwrap();
        let s = b.status();
        // est = 2000*1 + 2000*2 = 6000/1e6 = 0.006; fallback 0.05 wins as the unknown-cost charge
        assert!(close(s.committed_cost_usd, 0.05), "{s:?}");
        assert_eq!(s.committed_tokens, 4000);

        let r = b.admit(M, 4000, "generate").await.unwrap();
        let partial = Usage { prompt_tokens: Some(10), ..Default::default() };
        b.settle(r, M, Some(&partial), false).await.unwrap();
        assert_eq!(b.status().committed_tokens, 8000, "estimate kept, never the 10 reported");
    }

    #[tokio::test]
    async fn settle_is_idempotent_and_unknown_ids_fail() {
        let b = SharedBudget::with_limits(BudgetLimits::tokens(10_000)).unwrap();
        let r = b.admit(M, 100, "generate").await.unwrap();
        b.settle(r.clone(), M, Some(&usage(10, 10)), false).await.unwrap();
        b.settle(r.clone(), M, Some(&usage(99, 99)), false).await.unwrap();
        assert_eq!(b.status().committed_tokens, 20, "second settlement is a no-op");
        let err = b.settle(ReservationId("res_bogus".into()), M, None, false).await.unwrap_err();
        assert!(matches!(err, NexuraError::NotFound(_)));
    }

    #[tokio::test]
    async fn explicit_release_frees_everything() {
        let b = SharedBudget::with_limits(BudgetLimits::tokens(1000)).unwrap();
        let r = b.admit(M, 900, "generate").await.unwrap();
        b.release(&r).unwrap();
        assert_eq!(b.status().reserved_tokens, 0);
        b.release(&r).unwrap();
        b.settle(r, M, Some(&usage(1, 1)), false).await.unwrap();
        assert_eq!(b.status().committed_tokens, 0);
    }

    #[tokio::test]
    async fn unknown_pricing_is_denied_under_cost_cap_only() {
        let capped = SharedBudget::with_limits(BudgetLimits::cost(5.0)).unwrap();
        let err = capped.admit("mystery-model", 100, "generate").await.unwrap_err();
        assert!(err.to_string().contains("Unknown pricing"));
        // tokens-only budget admits unpriced models
        let tokens_only = SharedBudget::with_limits(BudgetLimits::tokens(1000)).unwrap();
        tokens_only.admit("mystery-model", 100, "generate").await.unwrap();
        // opt-out
        let lax = SharedBudget::builder().max_cost_usd(5.0).deny_unknown_pricing(false).build().unwrap();
        let r = lax.admit("mystery-model", 100, "generate").await.unwrap();
        // unpriced charges the conservative fallback cost
        lax.settle(r, "mystery-model", Some(&usage(10, 10)), false).await.unwrap();
        assert!(close(lax.status().committed_cost_usd, 0.05));
    }

    #[tokio::test]
    async fn invalid_admission_arguments_fail_closed() {
        let b = SharedBudget::with_limits(BudgetLimits::default()).unwrap();
        assert!(b.admit("", 10, "generate").await.is_err());
        assert!(b.admit(M, 0, "generate").await.is_err());
    }

    #[tokio::test]
    async fn concurrent_admissions_cannot_overspend() {
        let b = SharedBudget::with_limits(BudgetLimits::tokens(1000)).unwrap();
        let mut tasks = Vec::new();
        for _ in 0..50 {
            let b = b.clone();
            tasks.push(tokio::spawn(async move { b.admit(M, 100, "generate").await.is_ok() }));
        }
        let mut ok = 0;
        for t in tasks {
            if t.await.unwrap() {
                ok += 1;
            }
        }
        assert_eq!(ok, 10);
        assert_eq!(b.status().reserved_tokens, 1000);
    }

    #[tokio::test]
    async fn child_scopes_respect_ancestors_and_roll_up() {
        let parent = SharedBudget::builder().name("workspace").max_tokens(1000).build().unwrap();
        let a = parent.child(BudgetLimits::default(), "run-a").unwrap();
        let b = parent.child(BudgetLimits::tokens(300), "run-b").unwrap();
        let c = parent.child(BudgetLimits::default(), "run-c").unwrap();
        let ra = a.admit(M, 600, "generate").await.unwrap();
        let err = b.admit(M, 500, "generate").await.unwrap_err();
        assert!(err.to_string().contains("run-b") || err.to_string().contains("workspace"), "{err}");
        let err = c.admit(M, 500, "generate").await.unwrap_err();
        assert!(err.to_string().contains("workspace"), "parent limit hit: {err}");
        b.admit(M, 300, "generate").await.unwrap();
        assert!(b.admit(M, 1, "generate").await.is_err(), "child's own limit");
        a.settle(ra, M, Some(&usage(100, 100)), false).await.unwrap();
        assert_eq!(a.status().committed_tokens, 200);
        let p = parent.status();
        assert_eq!(p.committed_tokens, 200);
        assert_eq!(p.reserved_tokens, 300);
        assert_eq!(p.remaining_tokens, Some(500));
        assert_eq!(b.status().committed_tokens, 0);
    }

    #[tokio::test]
    async fn exhaustion_flag() {
        let b = SharedBudget::with_limits(BudgetLimits::tokens(100)).unwrap();
        let r = b.admit(M, 100, "generate").await.unwrap();
        assert!(b.status().is_exhausted);
        b.settle(r, M, None, true).await.unwrap();
        assert!(!b.status().is_exhausted);
    }

    #[tokio::test]
    async fn settled_calls_are_recorded_in_ledger() {
        let ledger = Arc::new(UsageLedger::new());
        let b = SharedBudget::builder().name("run-7").max_tokens(100_000).ledger(ledger.clone()).build().unwrap();
        let r = b.admit(M, 1000, "generate").await.unwrap();
        b.settle(r, M, Some(&usage(1_000_000, 0)), false).await.unwrap();
        let t = ledger.run_totals("run-7").unwrap();
        assert_eq!(t.calls, 1);
        assert!(close(t.cost_usd, 1.0));
    }

    #[test]
    fn builder_validates() {
        assert!(SharedBudget::builder().max_cost_usd(-1.0).build().is_err());
        assert!(SharedBudget::builder().max_cost_usd(f64::NAN).build().is_err());
        assert!(SharedBudget::builder().conservative_unreported_cost_usd(-1.0).build().is_err());
    }

    #[test]
    fn complete_usage_rules() {
        assert!(is_complete(&usage(1, 1)));
        assert!(!is_complete(&usage(0, 0)));
        assert!(!is_complete(&Usage { prompt_tokens: Some(5), ..Default::default() }));
        let inconsistent = Usage { prompt_tokens: Some(5), completion_tokens: Some(5), total_tokens: Some(3), ..Default::default() };
        assert!(!is_complete(&inconsistent));
        let mut flagged = usage(5, 5);
        flagged.is_complete = false;
        assert!(!is_complete(&flagged));
    }
}
