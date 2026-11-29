//! TTL support shared by every [`BaseStore`](super::BaseStore) backend: clocks, [`TTLConfig`],
//! the per-put [`PutTtl`] choice and the background sweeper.

use std::sync::{Arc, Weak};
use std::time::Duration;

use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use tokio::task::JoinHandle;

use super::BaseStore;
use crate::error::GraphError;

/// Source of "now" for stores, so TTL behaviour can be tested deterministically.
pub trait Clock: Send + Sync {
    /// Current time.
    fn now(&self) -> DateTime<Utc>;
}

/// The wall clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> DateTime<Utc> {
        Utc::now()
    }
}

/// A clock that only moves when told to. Clones share the same time.
#[derive(Debug, Clone)]
pub struct ManualClock {
    now: Arc<Mutex<DateTime<Utc>>>,
}

impl ManualClock {
    /// Start at `start`.
    pub fn new(start: DateTime<Utc>) -> Self {
        ManualClock { now: Arc::new(Mutex::new(start)) }
    }
    /// Move time forward (or backward with a negative duration).
    pub fn advance(&self, by: chrono::Duration) {
        let mut n = self.now.lock();
        *n += by;
    }
    /// Jump to an absolute time.
    pub fn set(&self, to: DateTime<Utc>) {
        *self.now.lock() = to;
    }
}

impl Clock for ManualClock {
    fn now(&self) -> DateTime<Utc> {
        *self.now.lock()
    }
}

/// Store-wide TTL behaviour (Python `TTLConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct TTLConfig {
    /// TTL in minutes applied to puts that do not say otherwise (`None` = no expiry).
    pub default_ttl: Option<f64>,
    /// Refresh the TTL of items returned by `get` / `search` unless the call says otherwise.
    pub refresh_on_read: bool,
    /// Suggested interval of the background sweeper (see [`start_ttl_sweeper`]).
    pub sweep_interval_minutes: Option<u64>,
    /// Hide expired-but-not-yet-swept items from reads (`get`, `search`, `list_namespaces`).
    /// Python defaults this to `false`; here it defaults to `true`.
    pub omit_expired: bool,
}

impl Default for TTLConfig {
    fn default() -> Self {
        TTLConfig { default_ttl: None, refresh_on_read: true, sweep_interval_minutes: None, omit_expired: true }
    }
}

impl TTLConfig {
    /// Config with a default item TTL in minutes.
    pub fn with_default_ttl(minutes: f64) -> Self {
        TTLConfig { default_ttl: Some(minutes), ..Default::default() }
    }
    /// The sweep interval as a [`Duration`], when configured.
    pub fn sweep_interval(&self) -> Option<Duration> {
        self.sweep_interval_minutes.map(|m| Duration::from_secs(m.saturating_mul(60)))
    }
}

/// TTL choice of one `put` (Python `NOT_PROVIDED` / `None` / minutes).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PutTtl {
    /// Use the store's `default_ttl`.
    #[default]
    Default,
    /// Explicitly no expiry.
    Never,
    /// Expire this many minutes after the last access.
    Minutes(f64),
}

/// Effective TTL (minutes) of a put: the explicit choice, else the config default. Rejects
/// non-finite or negative values.
pub fn resolve_put_ttl(config: Option<&TTLConfig>, ttl: PutTtl) -> Result<Option<f64>, GraphError> {
    match ttl {
        PutTtl::Default => Ok(config.and_then(|c| c.default_ttl)),
        PutTtl::Never => Ok(None),
        PutTtl::Minutes(m) if m.is_finite() && m >= 0.0 => Ok(Some(m)),
        PutTtl::Minutes(m) => Err(GraphError::Store(format!("TTL must be a finite, non-negative number of minutes. Got: {m}"))),
    }
}

/// Whether a read refreshes TTLs: the explicit choice, else `refresh_on_read` (default `true`).
pub fn resolve_refresh(config: Option<&TTLConfig>, refresh_ttl: Option<bool>) -> bool {
    refresh_ttl.unwrap_or_else(|| config.is_none_or(|c| c.refresh_on_read))
}

/// `now + minutes`.
pub fn expiry_after(now: DateTime<Utc>, minutes: f64) -> DateTime<Utc> {
    now + chrono::Duration::microseconds((minutes * 60_000_000.0).round() as i64)
}

/// Spawn a task calling [`BaseStore::sweep_ttl`] every `interval` (first sweep after one
/// interval). The task ends when the handle is aborted or the last `Arc` of the store is gone;
/// sweep errors are logged and do not stop it.
pub fn start_ttl_sweeper<S: BaseStore + ?Sized + 'static>(store: &Arc<S>, interval: Duration) -> JoinHandle<()> {
    let weak: Weak<S> = Arc::downgrade(store);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(interval).await;
            let Some(s) = weak.upgrade() else { break };
            match s.sweep_ttl().await {
                Ok(n) if n > 0 => tracing::debug!(removed = n, "store TTL sweep"),
                Ok(_) => {}
                Err(e) => tracing::warn!(error = %e, "store TTL sweep failed"),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn put_ttl_resolution() {
        let cfg = TTLConfig::with_default_ttl(5.0);
        assert_eq!(resolve_put_ttl(Some(&cfg), PutTtl::Default).unwrap(), Some(5.0));
        assert_eq!(resolve_put_ttl(Some(&cfg), PutTtl::Never).unwrap(), None);
        assert_eq!(resolve_put_ttl(Some(&cfg), PutTtl::Minutes(1.5)).unwrap(), Some(1.5));
        assert_eq!(resolve_put_ttl(None, PutTtl::Default).unwrap(), None);
        assert!(resolve_put_ttl(None, PutTtl::Minutes(-1.0)).is_err());
        assert!(resolve_put_ttl(None, PutTtl::Minutes(f64::INFINITY)).is_err());
    }

    #[test]
    fn refresh_resolution_and_defaults() {
        assert!(resolve_refresh(None, None));
        let off = TTLConfig { refresh_on_read: false, ..TTLConfig::default() };
        assert!(!resolve_refresh(Some(&off), None));
        assert!(resolve_refresh(Some(&off), Some(true)));
        assert!(!resolve_refresh(Some(&TTLConfig::default()), Some(false)));
        assert!(TTLConfig::default().omit_expired);
        assert_eq!(TTLConfig { sweep_interval_minutes: Some(2), ..TTLConfig::default() }.sweep_interval(), Some(Duration::from_secs(120)));
    }

    #[test]
    fn manual_clock_and_expiry() {
        let start = Utc.with_ymd_and_hms(2030, 1, 1, 0, 0, 0).unwrap();
        let c = ManualClock::new(start);
        let c2 = c.clone();
        c.advance(chrono::Duration::seconds(90));
        assert_eq!(c2.now(), start + chrono::Duration::seconds(90));
        assert_eq!(expiry_after(start, 0.5), start + chrono::Duration::seconds(30));
        c.set(start);
        assert_eq!(c2.now(), start);
    }
}
