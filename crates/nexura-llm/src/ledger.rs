//! [`UsageLedger`]: thread-safe usage and cost accumulation by run, agent and model, plus
//! [`MeteredModel`], which feeds it from every call.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, ModelResponse, ProviderCapabilities, Result, StreamDelta, Usage,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::pricing::PriceTable;

/// One model call as recorded in the ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageRecord {
    /// Run the call belongs to.
    pub run_id: Option<String>,
    /// Agent that made the call.
    pub agent: Option<String>,
    /// Model id.
    pub model_id: String,
    /// Usage the provider reported; `None` when it reported nothing.
    pub usage: Option<Usage>,
    /// Exact cost in USD when known (filled from the ledger's price table when absent).
    pub cost_usd: Option<f64>,
    /// True when the call failed or was cancelled.
    pub failed: bool,
    /// Milliseconds since the Unix epoch.
    pub timestamp_ms: u64,
}

impl UsageRecord {
    /// A successful call with the given usage (cost left for the ledger to price).
    pub fn new(model_id: impl Into<String>, usage: Option<Usage>) -> Self {
        Self {
            run_id: None,
            agent: None,
            model_id: model_id.into(),
            usage,
            cost_usd: None,
            failed: false,
            timestamp_ms: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0),
        }
    }

    /// Attribute the call to a run.
    pub fn run(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    /// Attribute the call to an agent.
    pub fn agent(mut self, agent: impl Into<String>) -> Self {
        self.agent = Some(agent.into());
        self
    }

    /// Mark the call as failed.
    pub fn failed(mut self) -> Self {
        self.failed = true;
        self
    }

    /// Provide the exact cost explicitly.
    pub fn cost(mut self, usd: f64) -> Self {
        self.cost_usd = Some(usd);
        self
    }
}

/// Accumulated usage for a run, agent or model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageTotals {
    /// Calls recorded.
    pub calls: u64,
    /// Of those, calls that failed or were cancelled.
    pub failed_calls: u64,
    /// Calls that reported no usage at all.
    pub unreported_calls: u64,
    /// Calls whose exact cost is unknown (unpriced model or incomplete usage). They contribute to
    /// `usage` where tokens were reported but nothing to `cost_usd`.
    pub unpriced_calls: u64,
    /// Summed token usage. Fields stay `None` until some call reports them, and `is_complete` turns
    /// false as soon as a call reports partial or no usage (see [`Usage::add`]).
    pub usage: Usage,
    /// Sum of exactly-known costs in USD.
    pub cost_usd: f64,
}

impl Default for UsageTotals {
    fn default() -> Self {
        Self { calls: 0, failed_calls: 0, unreported_calls: 0, unpriced_calls: 0, usage: Usage::default(), cost_usd: 0.0 }
    }
}

impl UsageTotals {
    fn add(&mut self, r: &UsageRecord) {
        self.calls += 1;
        if r.failed {
            self.failed_calls += 1;
        }
        match &r.usage {
            Some(u) if u.is_reported() => self.usage = self.usage.add(Some(u)),
            _ => {
                self.unreported_calls += 1;
                self.usage = self.usage.add(None);
            }
        }
        match r.cost_usd {
            Some(c) => self.cost_usd += c,
            None => self.unpriced_calls += 1,
        }
    }
}

#[derive(Default)]
struct Inner {
    total: UsageTotals,
    by_run: BTreeMap<String, UsageTotals>,
    by_agent: BTreeMap<String, UsageTotals>,
    by_model: BTreeMap<String, UsageTotals>,
    entries: VecDeque<UsageRecord>,
}

/// Thread-safe accumulation of model usage and cost.
///
/// Totals are kept per run, per agent, per model and overall, and never fabricate numbers: unknown
/// token counts stay `None`, calls with unknown cost are counted in `unpriced_calls`. The most recent
/// `max_entries` records are also retained for inspection (totals are unaffected by trimming).
pub struct UsageLedger {
    prices: Option<Arc<PriceTable>>,
    max_entries: usize,
    inner: Mutex<Inner>,
}

impl Default for UsageLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl UsageLedger {
    /// A ledger without a price table (costs only when a record carries one).
    pub fn new() -> Self {
        Self { prices: None, max_entries: 10_000, inner: Mutex::new(Inner::default()) }
    }

    /// Price records that do not carry a cost using `prices`.
    pub fn with_prices(mut self, prices: Arc<PriceTable>) -> Self {
        self.prices = Some(prices);
        self
    }

    /// Retain at most this many individual records (default 10 000).
    pub fn with_max_entries(mut self, n: usize) -> Self {
        self.max_entries = n;
        self
    }

    /// Add a record to all aggregates.
    pub fn record(&self, mut rec: UsageRecord) {
        if rec.cost_usd.is_none() {
            // Failed calls with reported usage are still billable, so they are priced too.
            if let Some(p) = &self.prices {
                rec.cost_usd = p.exact_cost_usd(&rec.model_id, rec.usage.as_ref());
            }
        }
        let mut g = self.inner.lock();
        g.total.add(&rec);
        if let Some(r) = &rec.run_id {
            g.by_run.entry(r.clone()).or_default().add(&rec);
        }
        if let Some(a) = &rec.agent {
            g.by_agent.entry(a.clone()).or_default().add(&rec);
        }
        g.by_model.entry(rec.model_id.clone()).or_default().add(&rec);
        if self.max_entries > 0 {
            if g.entries.len() == self.max_entries {
                g.entries.pop_front();
            }
            g.entries.push_back(rec);
        }
    }

    /// Totals over everything recorded.
    pub fn total(&self) -> UsageTotals {
        self.inner.lock().total.clone()
    }

    /// Totals for one run.
    pub fn run_totals(&self, run_id: &str) -> Option<UsageTotals> {
        self.inner.lock().by_run.get(run_id).cloned()
    }

    /// Totals for one agent.
    pub fn agent_totals(&self, agent: &str) -> Option<UsageTotals> {
        self.inner.lock().by_agent.get(agent).cloned()
    }

    /// Totals for one model.
    pub fn model_totals(&self, model_id: &str) -> Option<UsageTotals> {
        self.inner.lock().by_model.get(model_id).cloned()
    }

    /// All per-run totals.
    pub fn runs(&self) -> BTreeMap<String, UsageTotals> {
        self.inner.lock().by_run.clone()
    }

    /// All per-agent totals.
    pub fn agents(&self) -> BTreeMap<String, UsageTotals> {
        self.inner.lock().by_agent.clone()
    }

    /// All per-model totals.
    pub fn models(&self) -> BTreeMap<String, UsageTotals> {
        self.inner.lock().by_model.clone()
    }

    /// The retained records, oldest first.
    pub fn entries(&self) -> Vec<UsageRecord> {
        self.inner.lock().entries.iter().cloned().collect()
    }
}

/// Records every call of the wrapped model in a [`UsageLedger`], attributed through
/// `ExecutionContext::run_id` and `agent_name`. Failed, dropped and cancelled calls are recorded as
/// failed (with the latest usage a stream reported).
pub struct MeteredModel<M> {
    inner: M,
    ledger: Arc<UsageLedger>,
}

impl<M> MeteredModel<M> {
    /// Wrap `inner`.
    pub fn new(inner: M, ledger: Arc<UsageLedger>) -> Self {
        Self { inner, ledger }
    }

    /// The ledger being fed.
    pub fn ledger(&self) -> &Arc<UsageLedger> {
        &self.ledger
    }

}

impl<M: ChatModel> MeteredModel<M> {
    fn record(&self, ctx: &ExecutionContext, usage: Option<Usage>, failed: bool) {
        record_call(&self.ledger, self.inner.model_id().to_string(), ctx, usage, failed);
    }
}

fn record_call(ledger: &UsageLedger, model_id: String, ctx: &ExecutionContext, usage: Option<Usage>, failed: bool) {
    let mut rec = UsageRecord::new(model_id, usage);
    rec.run_id = ctx.run_id.clone();
    rec.agent = ctx.agent_name.clone();
    rec.failed = failed;
    ledger.record(rec);
}

struct StreamRecorder {
    ledger: Arc<UsageLedger>,
    model_id: String,
    run_id: Option<String>,
    agent: Option<String>,
    usage: Option<Usage>,
    done: bool,
}

impl StreamRecorder {
    fn finish(&mut self, failed: bool) {
        if self.done {
            return;
        }
        self.done = true;
        let mut rec = UsageRecord::new(self.model_id.clone(), self.usage.take());
        rec.run_id = self.run_id.take();
        rec.agent = self.agent.take();
        rec.failed = failed;
        self.ledger.record(rec);
    }
}

impl Drop for StreamRecorder {
    fn drop(&mut self) {
        self.finish(true);
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for MeteredModel<M> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        match self.inner.generate(request, ctx).await {
            Ok(r) => {
                self.record(ctx, r.usage.clone(), false);
                Ok(r)
            }
            Err(e) => {
                self.record(ctx, None, true);
                Err(e)
            }
        }
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let mut inner = match self.inner.stream(request, ctx).await {
            Ok(s) => s,
            Err(e) => {
                self.record(ctx, None, true);
                return Err(e);
            }
        };
        let mut rec = StreamRecorder {
            ledger: self.ledger.clone(),
            model_id: self.inner.model_id().to_string(),
            run_id: ctx.run_id.clone(),
            agent: ctx.agent_name.clone(),
            usage: None,
            done: false,
        };
        Ok(Box::pin(async_stream::try_stream! {
            while let Some(item) = inner.next().await {
                match item {
                    Ok(d) => {
                        if let StreamDelta::Usage { usage } = &d {
                            rec.usage = Some(usage.clone());
                        }
                        yield d;
                    }
                    Err(e) => {
                        rec.finish(true);
                        Err(e)?;
                    }
                }
            }
            rec.finish(false);
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeChatModel, Response};
    use crate::pricing::ModelPrice;
    use nexura_core::{collect_stream, Message};

    fn prices() -> Arc<PriceTable> {
        let mut t = PriceTable::default();
        t.insert(ModelPrice::new("m", 1.0, 2.0)).unwrap();
        Arc::new(t)
    }

    #[test]
    fn accumulates_by_run_agent_model() {
        let l = UsageLedger::new().with_prices(prices());
        l.record(UsageRecord::new("m", Some(Usage::new(1_000_000, 0))).run("r1").agent("a"));
        l.record(UsageRecord::new("m", Some(Usage::new(0, 1_000_000))).run("r1").agent("b"));
        l.record(UsageRecord::new("m", Some(Usage::new(500_000, 0))).run("r2").agent("a"));
        let r1 = l.run_totals("r1").unwrap();
        assert_eq!(r1.calls, 2);
        assert_eq!(r1.usage.total_tokens, Some(2_000_000));
        assert!((r1.cost_usd - 3.0).abs() < 1e-9);
        assert!((l.agent_totals("a").unwrap().cost_usd - 1.5).abs() < 1e-9);
        assert_eq!(l.agent_totals("b").unwrap().calls, 1);
        assert_eq!(l.model_totals("m").unwrap().calls, 3);
        assert_eq!(l.total().calls, 3);
        assert!((l.total().cost_usd - 3.5).abs() < 1e-9);
        assert!(l.run_totals("nope").is_none());
        assert_eq!(l.runs().len(), 2);
        assert_eq!(l.agents().len(), 2);
        assert_eq!(l.models().len(), 1);
    }

    #[test]
    fn unknowns_stay_unknown() {
        let l = UsageLedger::new().with_prices(prices());
        l.record(UsageRecord::new("m", None).run("r"));
        l.record(UsageRecord::new("unpriced", Some(Usage::new(10, 10))).run("r"));
        let t = l.run_totals("r").unwrap();
        assert_eq!(t.unreported_calls, 1);
        assert_eq!(t.unpriced_calls, 2);
        assert_eq!(t.cost_usd, 0.0);
        assert_eq!(t.usage.total_tokens, Some(20));
        assert!(!t.usage.is_complete);
        // An all-unreported ledger keeps token fields None rather than 0.
        let l2 = UsageLedger::new();
        l2.record(UsageRecord::new("m", None));
        assert_eq!(l2.total().usage.total_tokens, None);
    }

    #[test]
    fn explicit_cost_wins_and_entries_are_bounded() {
        let l = UsageLedger::new().with_prices(prices()).with_max_entries(2);
        for i in 0..5 {
            l.record(UsageRecord::new("m", Some(Usage::new(1, 1))).run(format!("r{i}")).cost(1.0));
        }
        assert_eq!(l.total().calls, 5);
        assert!((l.total().cost_usd - 5.0).abs() < 1e-9);
        let e = l.entries();
        assert_eq!(e.len(), 2);
        assert_eq!(e[0].run_id.as_deref(), Some("r3"));
    }

    #[test]
    fn concurrent_recording_is_exact() {
        let l = Arc::new(UsageLedger::new().with_prices(prices()));
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let l = l.clone();
                std::thread::spawn(move || {
                    for _ in 0..250 {
                        l.record(UsageRecord::new("m", Some(Usage::new(10, 5))).run(format!("r{}", t % 2)).agent("a"));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let t = l.total();
        assert_eq!(t.calls, 2000);
        assert_eq!(t.usage.prompt_tokens, Some(20_000));
        assert_eq!(t.usage.completion_tokens, Some(10_000));
        assert_eq!(l.run_totals("r0").unwrap().calls, 1000);
        assert_eq!(l.agent_totals("a").unwrap().calls, 2000);
    }

    #[tokio::test]
    async fn metered_model_records_with_context_identity() {
        let ledger = Arc::new(UsageLedger::new().with_prices(prices()));
        let fake = FakeChatModel::new(vec![Response::text("a").with_tokens(100, 50), Response::server_error(500), Response::text("streamed").with_tokens(7, 3)])
            .with_model_id("m");
        let m = MeteredModel::new(fake, ledger.clone());
        let mut ctx = ExecutionContext::new().with_run_id("run-1");
        ctx.agent_name = Some("planner".into());
        let req = || GenerationRequest::new(vec![Message::user("x")]);
        m.generate(req(), &ctx).await.unwrap();
        assert!(m.generate(req(), &ctx).await.is_err());
        collect_stream(m.stream(req(), &ctx).await.unwrap()).await.unwrap();
        let t = ledger.run_totals("run-1").unwrap();
        assert_eq!((t.calls, t.failed_calls), (3, 1));
        assert_eq!(t.usage.prompt_tokens, Some(107));
        assert_eq!(ledger.agent_totals("planner").unwrap().calls, 3);
    }

    #[tokio::test]
    async fn dropped_stream_is_recorded_as_failed() {
        let ledger = Arc::new(UsageLedger::new());
        let m = MeteredModel::new(FakeChatModel::new([Response::text("a long streamed text").with_tokens(5, 5)]), ledger.clone());
        let s = m.stream(GenerationRequest::new(vec![Message::user("x")]), &ExecutionContext::new()).await.unwrap();
        drop(s);
        let t = ledger.total();
        assert_eq!((t.calls, t.failed_calls), (1, 1));
    }
}
