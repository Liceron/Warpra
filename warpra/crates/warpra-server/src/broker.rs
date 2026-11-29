//! Stream fan-out (spec 12.6 / 7.11 / 5.10): per-run broadcast + event log, and thread-level events.
//!
//! [`Broker`] is the implementation for every backend. The owning worker assigns sequence numbers and
//! publishes each event to an in-process `tokio::sync::broadcast` channel (capacity 1024) and to the
//! run event log (Postgres: every event, followed by `NOTIFY nexura_lgs_events`; SQLite / memory: only
//! resumable runs and control events). Subscribers replay the log after their `Last-Event-ID`, then
//! follow the live channel, re-reading the log on notifications and every second (cross-replica runs,
//! lagging receivers, lost notifications) and deduplicating by sequence number.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures::stream::BoxStream;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::Value;
use tokio::sync::{broadcast, watch};
use uuid::Uuid;

use crate::db::{DbResult, RunEventRow, RunRow};
use crate::model::{CheckpointAddr, RunStatus};
use crate::queue::RunStore;
use crate::sse::SseEvent;

/// One published run event with its sequence number.
#[derive(Debug, Clone, PartialEq)]
pub struct RunEvent {
    /// Run.
    pub run_id: Uuid,
    /// 1-based gap-free sequence number.
    pub seq: i64,
    /// The SSE event (id filled for resumable runs by the subscriber).
    pub event: SseEvent,
}

/// Thread-level events (spec 5.10).
#[derive(Debug, Clone, PartialEq)]
pub enum ThreadEvent {
    /// `run_start` `{run_id, assistant_id, created_at}`.
    RunStart {
        /// Run.
        run_id: Uuid,
        /// Assistant.
        assistant_id: Uuid,
        /// Creation time (wire format).
        created_at: String,
    },
    /// `run_done` `{run_id, status}`.
    RunDone {
        /// Run.
        run_id: Uuid,
        /// Final status.
        status: String,
    },
    /// `state_update` `{checkpoint, values, next}` on root checkpoint writes and `POST /state`.
    StateUpdate {
        /// New address.
        checkpoint: CheckpointAddr,
        /// Values (wire-converted).
        values: Value,
        /// Pending nodes.
        next: Vec<String>,
    },
    /// A run event forwarded for `run_modes`.
    Run(RunEvent),
}

impl ThreadEvent {
    /// SSE form (no `id:` lines on thread streams).
    pub fn to_sse(&self) -> SseEvent {
        match self {
            ThreadEvent::RunStart { run_id, assistant_id, created_at } => {
                SseEvent::new("run_start", serde_json::json!({"run_id": run_id, "assistant_id": assistant_id, "created_at": created_at}))
            }
            ThreadEvent::RunDone { run_id, status } => SseEvent::new("run_done", serde_json::json!({"run_id": run_id, "status": status})),
            ThreadEvent::StateUpdate { checkpoint, values, next } => {
                SseEvent::new("state_update", serde_json::json!({"checkpoint": checkpoint, "values": values, "next": next}))
            }
            ThreadEvent::Run(e) => SseEvent { id: None, ..e.event.clone() },
        }
    }
}

/// Control events (spec 7.10.3): logged on every backend and never filtered by `stream_mode`.
pub fn is_control_event(name: &str) -> bool {
    matches!(name, "metadata" | "error" | "end" | "command")
}

/// The terminal event of a finished run rebuilt from its row (event log purged, or missed).
pub fn terminal_from_row(r: &RunRow) -> SseEvent {
    match r.status {
        RunStatus::Success => SseEvent::end(),
        RunStatus::Interrupted if r.cancel_reason.is_none() => SseEvent::end(),
        RunStatus::Interrupted => SseEvent::error("RunCancelled", format!("run cancelled: {}", r.cancel_reason.as_deref().unwrap_or("user"))),
        _ => {
            let e = r.error.clone().unwrap_or(Value::Null);
            SseEvent::error(
                e.get("error").and_then(Value::as_str).unwrap_or(if r.status == RunStatus::Timeout { "TimeoutError" } else { "InternalError" }).to_string(),
                e.get("message").and_then(Value::as_str).unwrap_or("run failed").to_string(),
            )
        }
    }
}

/// Run event fan-out.
#[async_trait::async_trait]
pub trait StreamBroker: Send + Sync {
    /// Publish an event of a run; assigns and returns its `seq` (from the owner's counter when the run
    /// was opened here with [`StreamBroker::open_run`], else reserved in the database).
    async fn publish(&self, run_id: Uuid, event: SseEvent) -> DbResult<i64>;
    /// Events of a run with `seq > after_seq` (replayed from the log), then live ones; ends after the
    /// terminal event (or when the owner abandons the run, see [`StreamBroker::close_run`]).
    fn subscribe(&self, run_id: Uuid, after_seq: i64) -> BoxStream<'static, RunEvent>;
    /// Live thread events (never ends).
    fn subscribe_thread(&self, thread_id: Uuid) -> BoxStream<'static, ThreadEvent>;
    /// Publish a thread event.
    fn publish_thread(&self, thread_id: Uuid, event: ThreadEvent);
    /// The owner starts publishing a run: events get `first_seq`, `first_seq + 1`, ...; run events are
    /// also forwarded to the thread's subscribers.
    fn open_run(&self, run_id: Uuid, thread_id: Uuid, first_seq: i64, resumable: bool);
    /// The owner stops publishing; returns the next unused seq. `abandon` (drain, lost lease) ends the
    /// local subscribers' streams without a terminal event.
    fn close_run(&self, run_id: Uuid, abandon: bool) -> i64;
    /// The latest published (or logged) seq of a run.
    async fn last_seq(&self, run_id: Uuid) -> DbResult<i64>;
    /// True while some local subscriber follows the run.
    fn has_subscribers(&self, run_id: Uuid) -> bool;
    /// True while some local subscriber follows the thread.
    fn has_thread_subscribers(&self, thread_id: Uuid) -> bool;
    /// New events of a run were logged by another replica (`NOTIFY nexura_lgs_events`).
    fn notify_logged(&self, run_id: Uuid);
    /// Drop channels nobody uses any more.
    fn sweep(&self);
}

#[derive(Debug, Clone)]
enum Msg {
    Event(RunEvent),
    Close,
}

struct LiveRun {
    thread_id: Uuid,
    next: i64,
    resumable: bool,
    logged: u64,
    truncated: bool,
}

/// The broker of every backend.
pub struct Broker {
    me: Weak<Broker>,
    store: Arc<dyn RunStore>,
    /// Log every event (Postgres, for cross-replica joins).
    log_all: bool,
    max_events: u64,
    poll: Duration,
    pg: Option<sqlx::PgPool>,
    live: Mutex<HashMap<Uuid, LiveRun>>,
    chans: Mutex<HashMap<Uuid, broadcast::Sender<Msg>>>,
    threads: Mutex<HashMap<Uuid, broadcast::Sender<ThreadEvent>>>,
    logged: Mutex<HashMap<Uuid, watch::Sender<u64>>>,
}

impl Broker {
    /// A broker over `store`. `pg` enables full logging and `NOTIFY nexura_lgs_events`.
    pub fn new(store: Arc<dyn RunStore>, pg: Option<sqlx::PgPool>, max_events: u64) -> Arc<Self> {
        Arc::new_cyclic(|me| Broker {
            me: me.clone(),
            store,
            log_all: pg.is_some(),
            max_events,
            poll: Duration::from_secs(1),
            pg,
            live: Mutex::new(HashMap::new()),
            chans: Mutex::new(HashMap::new()),
            threads: Mutex::new(HashMap::new()),
            logged: Mutex::new(HashMap::new()),
        })
    }

    fn chan(&self, run_id: Uuid) -> broadcast::Sender<Msg> {
        self.chans.lock().entry(run_id).or_insert_with(|| broadcast::channel(1024).0).clone()
    }

    fn logged_rx(&self, run_id: Uuid) -> watch::Receiver<u64> {
        self.logged.lock().entry(run_id).or_insert_with(|| watch::channel(0).0).subscribe()
    }

    fn is_live(&self, run_id: Uuid) -> bool {
        self.live.lock().contains_key(&run_id)
    }

    fn row_event(r: &RunEventRow) -> RunEvent {
        RunEvent { run_id: r.run_id, seq: r.seq, event: SseEvent::new(r.event.clone(), r.data.clone().unwrap_or(Value::Null)) }
    }
}

enum Wake {
    Msg(Result<Msg, broadcast::error::RecvError>),
    Tick,
}

#[async_trait::async_trait]
impl StreamBroker for Broker {
    async fn publish(&self, run_id: Uuid, event: SseEvent) -> DbResult<i64> {
        let local = {
            let mut live = self.live.lock();
            live.get_mut(&run_id).map(|l| {
                let s = l.next;
                l.next += 1;
                (s, l.thread_id, l.resumable)
            })
        };
        let (seq, thread, resumable) = match local {
            Some((s, t, r)) => (s, Some(t), r),
            None => match self.store.reserve_seq(run_id).await? {
                Some(s) => (s, None, false),
                None => (0, None, false),
            },
        };
        let ev = RunEvent { run_id, seq, event };
        if let Some(tx) = self.chans.lock().get(&run_id) {
            let _ = tx.send(Msg::Event(ev.clone()));
        }
        if let Some(t) = thread {
            self.publish_thread(t, ThreadEvent::Run(ev.clone()));
        }
        if seq == 0 {
            return Ok(0);
        }
        let control = is_control_event(&ev.event.event);
        if self.log_all || resumable || control {
            let allowed = {
                let mut live = self.live.lock();
                match live.get_mut(&run_id) {
                    Some(l) if !control && l.logged >= self.max_events => {
                        let first = !l.truncated;
                        l.truncated = true;
                        Some(first)
                    }
                    Some(l) => {
                        l.logged += 1;
                        None
                    }
                    None => None,
                }
            };
            match allowed {
                Some(first) => {
                    if first {
                        self.store.set_log_truncated(run_id).await?;
                    }
                }
                None => {
                    let row = RunEventRow { run_id, seq, event: ev.event.event.clone(), data: Some(ev.event.data.clone()), created_at: crate::util::now() };
                    if let Err(e) = self.store.append_events(&[row]).await {
                        tracing::warn!(%run_id, seq, error = %e, "could not log run event");
                    } else if let Some(pool) = &self.pg {
                        let _ = sqlx::query("SELECT pg_notify('nexura_lgs_events', $1)").bind(format!("{run_id}:{seq}")).execute(pool).await;
                    }
                }
            }
        }
        Ok(seq)
    }

    fn subscribe(&self, run_id: Uuid, after_seq: i64) -> BoxStream<'static, RunEvent> {
        let mut rx = self.chan(run_id).subscribe();
        let mut logged = self.logged_rx(run_id);
        let me = self.me.clone();
        let poll = self.poll;
        let s = async_stream::stream! {
            let mut last = after_seq;
            let mut pending: Vec<RunEvent> = Vec::new();
            let mut first = true;
            loop {
                let Some(b) = me.upgrade() else { return };
                if !first {
                    let w = tokio::select! {
                        m = rx.recv() => Wake::Msg(m),
                        _ = logged.changed() => Wake::Tick,
                        _ = tokio::time::sleep(poll) => Wake::Tick,
                    };
                    match w {
                        Wake::Msg(Ok(Msg::Event(e))) => pending.push(e),
                        Wake::Msg(Ok(Msg::Close)) => return,
                        Wake::Msg(Err(broadcast::error::RecvError::Lagged(_))) | Wake::Tick => {}
                        Wake::Msg(Err(broadcast::error::RecvError::Closed)) => {
                            rx = b.chan(run_id).subscribe();
                        }
                    }
                }
                // drain whatever the live channel already holds before consulting the log
                loop {
                    match rx.try_recv() {
                        Ok(Msg::Event(e)) => pending.push(e),
                        Ok(Msg::Close) => {
                            for e in std::mem::take(&mut pending).into_iter().filter(|e| e.seq > last) {
                                yield e;
                            }
                            return;
                        }
                        Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                        Err(_) => break,
                    }
                }
                let reread = first || pending.first().is_none_or(|e| e.seq > last + 1);
                if reread {
                    match b.store.read_events(run_id, last).await {
                        Ok(rows) => pending.extend(rows.iter().map(Broker::row_event)),
                        Err(e) => tracing::warn!(%run_id, error = %e, "could not read the run event log"),
                    }
                }
                pending.sort_by_key(|e| e.seq);
                for e in std::mem::take(&mut pending) {
                    if e.seq <= last {
                        continue;
                    }
                    last = e.seq;
                    let terminal = e.event.is_terminal();
                    yield e;
                    if terminal {
                        return;
                    }
                }
                if reread && !first && !b.is_live(run_id) {
                    match b.store.get_run_by_id(run_id).await {
                        Ok(None) => {
                            yield RunEvent { run_id, seq: last + 1, event: SseEvent::error("RunCancelled", "run cancelled: the run was deleted") };
                            return;
                        }
                        Ok(Some(r)) if r.status.is_terminal() && r.ended_at.is_some_and(|e| crate::util::now() - e > chrono::Duration::seconds(2)) => {
                            if r.log_truncated {
                                yield RunEvent { run_id, seq: last + 1, event: SseEvent::new("error", serde_json::json!({"error": "ReplayUnavailable", "message": "the event log of this run was truncated"})) };
                            } else {
                                yield RunEvent { run_id, seq: last + 1, event: terminal_from_row(&r) };
                            }
                            return;
                        }
                        _ => {}
                    }
                }
                first = false;
            }
        };
        s.boxed()
    }

    fn subscribe_thread(&self, thread_id: Uuid) -> BoxStream<'static, ThreadEvent> {
        let rx = self.threads.lock().entry(thread_id).or_insert_with(|| broadcast::channel(1024).0).subscribe();
        tokio_stream_from(rx).boxed()
    }

    fn publish_thread(&self, thread_id: Uuid, event: ThreadEvent) {
        if let Some(tx) = self.threads.lock().get(&thread_id) {
            let _ = tx.send(event);
        }
    }

    fn open_run(&self, run_id: Uuid, thread_id: Uuid, first_seq: i64, resumable: bool) {
        self.chan(run_id);
        self.live.lock().insert(run_id, LiveRun { thread_id, next: first_seq.max(1), resumable, logged: 0, truncated: false });
    }

    fn close_run(&self, run_id: Uuid, abandon: bool) -> i64 {
        let next = self.live.lock().remove(&run_id).map(|l| l.next).unwrap_or(1);
        if abandon {
            if let Some(tx) = self.chans.lock().get(&run_id) {
                let _ = tx.send(Msg::Close);
            }
        }
        next
    }

    async fn last_seq(&self, run_id: Uuid) -> DbResult<i64> {
        if let Some(l) = self.live.lock().get(&run_id) {
            return Ok(l.next - 1);
        }
        self.store.max_seq(run_id).await
    }

    fn has_subscribers(&self, run_id: Uuid) -> bool {
        self.chans.lock().get(&run_id).is_some_and(|c| c.receiver_count() > 0)
    }

    fn has_thread_subscribers(&self, thread_id: Uuid) -> bool {
        self.threads.lock().get(&thread_id).is_some_and(|c| c.receiver_count() > 0)
    }

    fn notify_logged(&self, run_id: Uuid) {
        if let Some(tx) = self.logged.lock().get(&run_id) {
            tx.send_modify(|v| *v += 1);
        }
    }

    fn sweep(&self) {
        let live: std::collections::HashSet<Uuid> = self.live.lock().keys().copied().collect();
        self.chans.lock().retain(|id, c| live.contains(id) || c.receiver_count() > 0);
        self.logged.lock().retain(|_, w| w.receiver_count() > 0);
        self.threads.lock().retain(|_, c| c.receiver_count() > 0);
    }
}

/// A broadcast receiver as a stream (lagged items are skipped).
fn tokio_stream_from<T: Clone + Send + 'static>(mut rx: broadcast::Receiver<T>) -> impl futures::Stream<Item = T> + Send + 'static {
    async_stream::stream! {
        loop {
            match rx.recv().await {
                Ok(v) => yield v,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_event_sse() {
        let e = ThreadEvent::RunDone { run_id: Uuid::nil(), status: "success".into() }.to_sse();
        assert_eq!(e.event, "run_done");
        assert_eq!(e.data["status"], "success");
        let r = ThreadEvent::Run(RunEvent { run_id: Uuid::nil(), seq: 3, event: SseEvent::new("values", serde_json::json!({})).with_id(3) }).to_sse();
        assert_eq!(r.id, None);
        assert!(is_control_event("metadata") && !is_control_event("values"));
    }

    #[tokio::test]
    async fn replay_then_live_without_gaps() {
        let mem = Arc::new(crate::db::MemoryMetaStore::new());
        let tid = Uuid::new_v4();
        let rid = Uuid::now_v7();
        {
            let mut t = mem.tables();
            t.threads.insert(tid, crate::db::ThreadRow::new(tid, Default::default()));
        }
        use crate::queue::RunStore;
        let created = mem
            .create_run(
                crate::queue::NewRun {
                    run_id: rid,
                    thread_id: tid,
                    assistant_id: Uuid::nil(),
                    graph_id: "g".into(),
                    metadata: serde_json::json!({}),
                    kwargs: serde_json::json!({}),
                    multitask_strategy: Default::default(),
                    after_seconds: 0.0,
                    webhook: None,
                    thread: crate::queue::ThreadTarget::Existing,
                },
                100,
            )
            .await
            .unwrap();
        assert_eq!(created.run.status, RunStatus::Pending);
        let b = Broker::new(mem.clone(), None, 100);
        b.open_run(rid, tid, 1, true);
        for i in 0..3 {
            b.publish(rid, SseEvent::new("values", serde_json::json!({"i": i}))).await.unwrap();
        }
        let sub = b.subscribe(rid, 1);
        b.publish(rid, SseEvent::new("values", serde_json::json!({"i": 3}))).await.unwrap();
        b.publish(rid, SseEvent::end()).await.unwrap();
        let got: Vec<i64> = sub.map(|e| e.seq).collect().await;
        assert_eq!(got, vec![2, 3, 4, 5]);
        assert_eq!(b.close_run(rid, false), 6);
    }
}
