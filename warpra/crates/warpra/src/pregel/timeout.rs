//! Per-attempt node timeouts (`TimeoutPolicy`).
//!
//! Each timed attempt owns a [`Progress`] clock. The watchdog fires [`NodeTimeoutError`] when the
//! attempt exceeds `run_timeout` (hard wall clock) or goes `idle_timeout` without observable
//! progress. Progress signals (under `RefreshOn::Auto`): task writes, custom stream writes, message
//! and tool stream events, child task scheduling and explicit heartbeats; under
//! `RefreshOn::Heartbeat` only explicit heartbeats. Progress made inside a nested subgraph also
//! refreshes the enclosing task's clock, so a long-running subgraph node does not idle out.
//!
//! When the watchdog fires the scope is closed: later writes and stream output of that attempt
//! (for example from a task it spawned) are dropped, and the attempt future is cancelled.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use crate::error::{NodeTimeoutError, TimeoutKind};
use crate::types::{RefreshOn, TimeoutPolicy};

/// Progress clock of one attempt (and of the attempts of the enclosing graph, via `parent`).
pub(crate) struct Progress {
    start: Instant,
    last_nanos: AtomicU64,
    active: AtomicBool,
    refresh_auto: bool,
    parent: Option<Arc<Progress>>,
}

impl Progress {
    pub(crate) fn new(refresh_on: RefreshOn, parent: Option<Arc<Progress>>) -> Arc<Progress> {
        Arc::new(Progress { start: Instant::now(), last_nanos: AtomicU64::new(0), active: AtomicBool::new(true), refresh_auto: refresh_on == RefreshOn::Auto, parent })
    }

    fn mark(&self) {
        let n = self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.last_nanos.fetch_max(n, Ordering::Relaxed);
    }

    /// Record progress. `explicit` signals (heartbeats) always count; the others only under `Auto`.
    pub(crate) fn touch(&self, explicit: bool) {
        if explicit || self.refresh_auto {
            self.mark();
        }
        if let Some(p) = &self.parent {
            p.touch(explicit);
        }
    }

    /// Whether this attempt (and its enclosing attempts) is still open for writes.
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst) && self.parent.as_ref().is_none_or(|p| p.is_active())
    }

    pub(crate) fn close(&self) {
        self.active.store(false, Ordering::SeqCst);
    }

    fn idle_remaining(&self, idle: Duration) -> Duration {
        let last = Duration::from_nanos(self.last_nanos.load(Ordering::Relaxed));
        (last + idle).saturating_sub(self.start.elapsed())
    }
}

/// Run `fut` under `policy`. Returns the future's output, or the timeout error when a watchdog
/// fires first (the future is dropped, i.e. cancelled at its next await point).
pub(crate) async fn run_timed<T, F>(node: &str, policy: &TimeoutPolicy, progress: &Arc<Progress>, fut: F) -> Result<T, NodeTimeoutError>
where
    F: Future<Output = T>,
{
    let start = Instant::now();
    let idle = policy.idle_timeout.map(Duration::from_secs_f64);
    let run_deadline = policy.run_timeout.map(|s| start + Duration::from_secs_f64(s));
    tokio::pin!(fut);
    let idle_wait = async {
        match idle {
            Some(d) => loop {
                let rem = progress.idle_remaining(d);
                if rem.is_zero() {
                    break;
                }
                tokio::time::sleep(rem).await;
            },
            None => std::future::pending::<()>().await,
        }
    };
    let run_wait = async {
        match run_deadline {
            Some(dl) => tokio::time::sleep_until(dl).await,
            None => std::future::pending::<()>().await,
        }
    };
    tokio::pin!(idle_wait);
    tokio::pin!(run_wait);
    let kind = tokio::select! {
        biased;
        out = &mut fut => {
            progress.close();
            return Ok(out);
        }
        _ = &mut run_wait => TimeoutKind::Run,
        _ = &mut idle_wait => TimeoutKind::Idle,
    };
    progress.close();
    let elapsed = start.elapsed().as_secs_f64();
    Err(NodeTimeoutError::new(node, elapsed, kind, policy.idle_timeout, policy.run_timeout).expect("the fired timeout is configured"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[tokio::test]
    async fn run_timeout_fires_and_closes_the_scope() {
        let p = Progress::new(RefreshOn::Auto, None);
        let pol = TimeoutPolicy::default().with_run_timeout(ms(60));
        let e = run_timed("n", &pol, &p, tokio::time::sleep(Duration::from_secs(30))).await.unwrap_err();
        assert_eq!((e.kind, e.timeout), (TimeoutKind::Run, 0.06));
        assert!(!p.is_active());
    }

    #[tokio::test]
    async fn idle_timeout_is_refreshed_by_auto_progress_but_not_by_heartbeat_mode() {
        let pol = TimeoutPolicy::default().with_idle_timeout(ms(400));
        let p = Progress::new(RefreshOn::Auto, None);
        let p2 = p.clone();
        let busy = async move {
            for _ in 0..6 {
                tokio::time::sleep(ms(150)).await;
                p2.touch(false);
            }
            7
        };
        assert_eq!(run_timed("n", &pol, &p, busy).await.unwrap(), 7);

        let p = Progress::new(RefreshOn::Heartbeat, None);
        let p2 = p.clone();
        let busy = async move {
            for _ in 0..30 {
                tokio::time::sleep(ms(50)).await;
                p2.touch(false); // ignored under Heartbeat
            }
        };
        let pol = pol.with_refresh_on(RefreshOn::Heartbeat).with_idle_timeout(ms(200));
        assert_eq!(run_timed("n", &pol, &p, busy).await.unwrap_err().kind, TimeoutKind::Idle);
    }

    #[tokio::test]
    async fn child_progress_refreshes_the_parent_clock() {
        let parent = Progress::new(RefreshOn::Auto, None);
        let child = Progress::new(RefreshOn::Heartbeat, Some(parent.clone()));
        assert_eq!(parent.last_nanos.load(Ordering::Relaxed), 0);
        tokio::time::sleep(ms(30)).await;
        child.touch(false); // the child ignores it, the parent (Auto) counts it
        assert!(parent.last_nanos.load(Ordering::Relaxed) >= 30_000_000);
        assert_eq!(child.last_nanos.load(Ordering::Relaxed), 0);
    }
}
