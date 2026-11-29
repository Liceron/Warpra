//! Crons (spec 9): 5-field schedules evaluated in an IANA timezone ([`CronSchedule`], built on the
//! `cron` and `chrono-tz` crates), the [`CronStore`] seam implemented by every backend, and the
//! [`Scheduler`] tick that fires due crons.

use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use chrono_tz::Tz;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::db::{CronRow, DbResult};
use crate::error::ApiError;
use crate::model::{Page, SortOrder};

/// A parsed schedule (spec 9.1).
pub trait Schedule: Send + Sync {
    /// First matching instant strictly after `after` (`None` when there is none).
    fn next_after(&self, after: DateTime<Utc>) -> Option<DateTime<Utc>>;
}

// ------------------------------------------------------------------------------------------------
// Schedule parsing (spec 9.1)
// ------------------------------------------------------------------------------------------------

const MONTHS: [&str; 12] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const DAYS: [&str; 7] = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"];

fn invalid(msg: impl Into<String>) -> ApiError {
    ApiError::unprocessable("invalid_schedule", msg).with_param("schedule")
}

/// Expand one field (`*`, `a`, `a-b`, `*/n`, `a-b/n`, `a/n`, comma lists, names) to its values.
fn expand_field(field: &str, min: u32, max: u32, names: &[&str], name_base: u32, what: &str) -> Result<Vec<u32>, ApiError> {
    let value = |s: &str| -> Result<u32, ApiError> {
        if let Some(i) = names.iter().position(|n| n.eq_ignore_ascii_case(s)) {
            return Ok(i as u32 + name_base);
        }
        let v: u32 = s.parse().map_err(|_| {
            if s.contains(['L', 'l', 'W', 'w', '#', '?']) {
                invalid(format!("unsupported {what} value '{s}' (L, W, # and ? are not supported)"))
            } else {
                invalid(format!("invalid {what} value '{s}'"))
            }
        })?;
        if v < min || v > max {
            return Err(invalid(format!("{what} value {v} is outside {min}-{max}")));
        }
        Ok(v)
    };
    let mut out = Vec::new();
    for part in field.split(',') {
        if part.is_empty() {
            return Err(invalid(format!("empty element in the {what} field")));
        }
        let (range, step) = match part.split_once('/') {
            Some((r, s)) => {
                let st: u32 = s.parse().map_err(|_| invalid(format!("invalid step '{s}' in the {what} field")))?;
                if st == 0 {
                    return Err(invalid(format!("step 0 in the {what} field")));
                }
                (r, st)
            }
            None => (part, 1),
        };
        let (lo, hi) = if range == "*" {
            (min, max)
        } else if let Some((a, b)) = range.split_once('-') {
            let (a, b) = (value(a)?, value(b)?);
            if a > b {
                return Err(invalid(format!("descending range '{range}' in the {what} field")));
            }
            (a, b)
        } else {
            let a = value(range)?;
            (a, if part.contains('/') { max } else { a })
        };
        let mut v = lo;
        while v <= hi {
            out.push(v);
            v += step;
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn join(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// A validated 5-field schedule in a timezone (spec 9.1).
#[derive(Debug, Clone)]
pub struct CronSchedule {
    /// Matching schedules of the `cron` crate (two when day-of-month and day-of-week are both
    /// restricted: Vixie cron fires when either matches).
    parts: Vec<cron::Schedule>,
    tz: Tz,
}

impl CronSchedule {
    /// Parse `schedule` (5 fields or an `@alias`) evaluated in `timezone` (IANA name, `None` = UTC).
    /// 422 `invalid_schedule` / `invalid_timezone`.
    pub fn parse(schedule: &str, timezone: Option<&str>) -> Result<Self, ApiError> {
        let tz = match timezone {
            None => Tz::UTC,
            Some(name) => Tz::from_str(name).map_err(|_| ApiError::unprocessable("invalid_timezone", format!("unknown timezone '{name}'")).with_param("timezone"))?,
        };
        let s = schedule.trim();
        let expanded = match s.to_ascii_lowercase().as_str() {
            "@yearly" | "@annually" => "0 0 1 1 *".to_string(),
            "@monthly" => "0 0 1 * *".to_string(),
            "@weekly" => "0 0 * * 0".to_string(),
            "@daily" | "@midnight" => "0 0 * * *".to_string(),
            "@hourly" => "0 * * * *".to_string(),
            other if other.starts_with('@') => return Err(invalid(format!("unknown schedule alias '{s}'"))),
            _ => s.to_string(),
        };
        let fields: Vec<&str> = expanded.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(invalid(format!("a schedule has 5 fields (minute hour day-of-month month day-of-week), got {}", fields.len())));
        }
        let minutes = expand_field(fields[0], 0, 59, &[], 0, "minute")?;
        let hours = expand_field(fields[1], 0, 23, &[], 0, "hour")?;
        let dom = expand_field(fields[2], 1, 31, &[], 0, "day-of-month")?;
        let months = expand_field(fields[3], 1, 12, &MONTHS, 1, "month")?;
        let dow = expand_field(fields[4], 0, 7, &DAYS, 0, "day-of-week")?;
        let mut dow_names: Vec<&str> = dow.iter().map(|d| DAYS[(*d % 7) as usize]).collect();
        dow_names.dedup();
        let mut seen = std::collections::BTreeSet::new();
        dow_names.retain(|d| seen.insert(*d));
        let dom_star = fields[2].starts_with('*');
        let dow_star = fields[4].starts_with('*');
        let base = format!("0 {} {}", join(&minutes), join(&hours));
        let mon = join(&months);
        let dow_s = dow_names.join(",");
        let exprs: Vec<String> = match (dom_star, dow_star) {
            (true, true) => vec![format!("{base} * {mon} *")],
            (false, true) => vec![format!("{base} {} {mon} *", join(&dom))],
            (true, false) => vec![format!("{base} * {mon} {dow_s}")],
            (false, false) => vec![format!("{base} {} {mon} *", join(&dom)), format!("{base} * {mon} {dow_s}")],
        };
        let parts = exprs.iter().map(|e| cron::Schedule::from_str(e).map_err(|err| invalid(format!("invalid schedule: {err}")))).collect::<Result<Vec<_>, _>>()?;
        Ok(CronSchedule { parts, tz })
    }
}

impl Schedule for CronSchedule {
    fn next_after(&self, after: DateTime<Utc>) -> Option<DateTime<Utc>> {
        let local = after.with_timezone(&self.tz);
        self.parts
            .iter()
            .filter_map(|p| p.after(&local).take(3).map(|d| d.with_timezone(&Utc)).find(|d| *d > after))
            .min()
    }
}

/// `next_run_date` of a cron (spec 9.1): the first instant strictly after `now`, `None` when disabled,
/// unparsable or at / past `end_time`.
pub fn next_run_date(c: &CronRow, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    if !c.enabled {
        return None;
    }
    let s = CronSchedule::parse(&c.schedule, c.timezone.as_deref()).ok()?;
    let n = crate::util::trunc_micros(s.next_after(now)?);
    match c.end_time {
        Some(end) if n >= end => None,
        _ => Some(n),
    }
}

// ------------------------------------------------------------------------------------------------
// Store seam
// ------------------------------------------------------------------------------------------------

/// Cron search filters (spec 9.2).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CronFilter {
    /// Assistant.
    pub assistant_id: Option<Uuid>,
    /// Thread.
    pub thread_id: Option<Uuid>,
    /// Enabled flag.
    pub enabled: Option<bool>,
    /// Metadata containment.
    pub metadata: Option<Map<String, Value>>,
}

impl CronFilter {
    /// In-process evaluation (memory and SQLite backends).
    pub fn matches(&self, c: &CronRow) -> bool {
        self.assistant_id.is_none_or(|a| c.assistant_id == a)
            && self.thread_id.is_none_or(|t| c.thread_id == Some(t))
            && self.enabled.is_none_or(|e| c.enabled == e)
            && self.metadata.as_ref().is_none_or(|m| crate::util::json_contains(&c.metadata, &Value::Object(m.clone())))
    }
}

/// Cron sort fields (`CronSortBy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CronSort {
    /// Id.
    CronId,
    /// Assistant.
    AssistantId,
    /// Thread.
    ThreadId,
    /// Next fire.
    NextRunDate,
    /// End time.
    EndTime,
    /// Creation time (default).
    #[default]
    CreatedAt,
    /// Update time.
    UpdatedAt,
}

impl CronSort {
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "cron_id" => CronSort::CronId,
            "assistant_id" => CronSort::AssistantId,
            "thread_id" => CronSort::ThreadId,
            "next_run_date" => CronSort::NextRunDate,
            "end_time" => CronSort::EndTime,
            "created_at" => CronSort::CreatedAt,
            "updated_at" => CronSort::UpdatedAt,
            _ => return None,
        })
    }
    /// Column name.
    pub fn column(self) -> &'static str {
        match self {
            CronSort::CronId => "cron_id",
            CronSort::AssistantId => "assistant_id",
            CronSort::ThreadId => "thread_id",
            CronSort::NextRunDate => "next_run_date",
            CronSort::EndTime => "end_time",
            CronSort::CreatedAt => "created_at",
            CronSort::UpdatedAt => "updated_at",
        }
    }
}

/// Filter, sort (ties by id ascending) and paginate crons in process.
pub fn page_crons(rows: impl IntoIterator<Item = CronRow>, f: &CronFilter, sort: CronSort, order: SortOrder, limit: u64, offset: u64) -> Page<CronRow> {
    fn ord<T: Ord>(a: T, b: T, o: SortOrder) -> std::cmp::Ordering {
        match o {
            SortOrder::Asc => a.cmp(&b),
            SortOrder::Desc => b.cmp(&a),
        }
    }
    let mut v: Vec<CronRow> = rows.into_iter().filter(|c| f.matches(c)).collect();
    v.sort_by(|a, b| {
        let p = match sort {
            CronSort::CronId => ord(a.cron_id, b.cron_id, order),
            CronSort::AssistantId => ord(a.assistant_id, b.assistant_id, order),
            CronSort::ThreadId => ord(a.thread_id, b.thread_id, order),
            CronSort::NextRunDate => ord(a.next_run_date, b.next_run_date, order),
            CronSort::EndTime => ord(a.end_time, b.end_time, order),
            CronSort::CreatedAt => ord(a.created_at, b.created_at, order),
            CronSort::UpdatedAt => ord(a.updated_at, b.updated_at, order),
        };
        p.then(a.cron_id.cmp(&b.cron_id))
    });
    let total = v.len() as u64;
    Page { rows: v.into_iter().skip(offset as usize).take(limit as usize).collect(), total }
}

/// Computes the next fire time of a claimed cron at `now`.
pub type NextFire = dyn Fn(&CronRow, DateTime<Utc>) -> Option<DateTime<Utc>> + Send + Sync;

/// Cron queries (implemented for every backend).
#[async_trait]
pub trait CronStore: Send + Sync {
    /// Insert (422 `cron_limit` above `max_enabled` enabled crons; 404 when the thread is gone).
    async fn create_cron(&self, row: CronRow, max_enabled: u64) -> Result<CronRow, ApiError>;
    /// Get.
    async fn get_cron(&self, id: Uuid) -> DbResult<Option<CronRow>>;
    /// Replace the mutable fields (`schedule`, `timezone`, `end_time`, `enabled`, `payload`, `metadata`,
    /// `on_run_completed`, `next_run_date`); bumps `updated_at`.
    async fn update_cron(&self, row: &CronRow) -> DbResult<Option<CronRow>>;
    /// Delete.
    async fn delete_cron(&self, id: Uuid) -> DbResult<bool>;
    /// Search.
    async fn search_crons(&self, f: &CronFilter, sort_by: CronSort, order: SortOrder, limit: u64, offset: u64) -> DbResult<Page<CronRow>>;
    /// Count.
    async fn count_crons(&self, f: &CronFilter) -> DbResult<u64>;
    /// Atomically claim up to `limit` enabled crons due at `now` and advance their `next_run_date` with
    /// `next` (spec 9.3: `FOR UPDATE SKIP LOCKED` on Postgres, so two schedulers never fire one due
    /// instant twice). Returns the claimed rows as they were before the update.
    async fn fire_due(&self, now: DateTime<Utc>, limit: u64, next: &NextFire) -> DbResult<Vec<CronRow>>;
    /// Disable a cron (its assistant disappeared).
    async fn disable_cron(&self, id: Uuid) -> DbResult<()>;
}

// ------------------------------------------------------------------------------------------------
// Scheduler (spec 9.3)
// ------------------------------------------------------------------------------------------------

/// The scheduler task.
#[async_trait]
pub trait CronScheduler: Send + Sync {
    /// One tick; returns the number of fired crons.
    async fn tick(&self) -> DbResult<usize>;
}

/// Fires due crons through the run machinery of an [`crate::state::AppState`].
#[derive(Clone)]
pub struct Scheduler {
    state: crate::state::AppState,
}

impl Scheduler {
    /// Scheduler of an application.
    pub fn new(state: crate::state::AppState) -> Self {
        Scheduler { state }
    }

    /// One tick at `now` (a manual clock in tests): claim due crons, advance them, create their runs.
    pub async fn tick_at(&self, now: DateTime<Utc>) -> DbResult<usize> {
        let Some(store) = self.state.cron_store.clone() else { return Ok(0) };
        let next: Arc<NextFire> = Arc::new(|c: &CronRow, now: DateTime<Utc>| next_run_date(c, now));
        let due = store.fire_due(now, 100, &*next).await?;
        let mut fired = 0;
        for c in due {
            match crate::runs::fire_cron(&self.state, &c).await {
                Ok(()) => fired += 1,
                Err(e) if e.code == "assistant_not_found" || e.code == "graph_not_found" => {
                    tracing::warn!(cron_id = %c.cron_id, "cron assistant is gone; disabling the cron");
                    store.disable_cron(c.cron_id).await?;
                }
                Err(e) => tracing::warn!(cron_id = %c.cron_id, error = %e, "cron fire failed"),
            }
        }
        Ok(fired)
    }
}

#[async_trait]
impl CronScheduler for Scheduler {
    async fn tick(&self) -> DbResult<usize> {
        self.tick_at(crate::util::now()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, mo, d, h, mi, 0).unwrap()
    }

    #[test]
    fn parse_table() {
        for ok in ["* * * * *", "*/15 9-17 * * MON-FRI", "0 0 1,15 * *", "5 4 * JAN-MAR sun", "0 0 * * 7", "0 0 * * 0", "@daily", "@hourly", "@weekly", "@yearly", "@annually", "@monthly", "1-10/3 * * * *", "0 12 * * wed"] {
            assert!(CronSchedule::parse(ok, None).is_ok(), "{ok}");
        }
        for bad in ["* * * *", "* * * * * *", "61 * * * *", "* 24 * * *", "0 0 L * *", "0 0 15W * *", "0 0 * * 5#3", "0 0 ? * *", "@fortnightly", "*/0 * * * *", "5-1 * * * *", "x * * * *"] {
            let e = CronSchedule::parse(bad, None).unwrap_err();
            assert_eq!(e.code, "invalid_schedule", "{bad}");
        }
        assert_eq!(CronSchedule::parse("* * * * *", Some("Mars/Base")).unwrap_err().code, "invalid_timezone");
    }

    #[test]
    fn next_runs() {
        let s = CronSchedule::parse("*/15 * * * *", None).unwrap();
        assert_eq!(s.next_after(utc(2024, 1, 1, 10, 0)), Some(utc(2024, 1, 1, 10, 15)), "strictly after");
        // 0 and 7 are both Sunday; 2024-01-07 is a Sunday
        for dow in ["0", "7", "SUN"] {
            let s = CronSchedule::parse(&format!("0 9 * * {dow}"), None).unwrap();
            assert_eq!(s.next_after(utc(2024, 1, 3, 0, 0)), Some(utc(2024, 1, 7, 9, 0)), "{dow}");
        }
        // day-of-month OR day-of-week (Vixie): the 10th or any Monday; 2024-01-08 is a Monday
        let s = CronSchedule::parse("0 0 10 * MON", None).unwrap();
        assert_eq!(s.next_after(utc(2024, 1, 3, 0, 0)), Some(utc(2024, 1, 8, 0, 0)));
        assert_eq!(s.next_after(utc(2024, 1, 8, 0, 0)), Some(utc(2024, 1, 10, 0, 0)));
        // only one restricted: AND with '*' is plain matching
        let s = CronSchedule::parse("0 0 10 * *", None).unwrap();
        assert_eq!(s.next_after(utc(2024, 1, 3, 0, 0)), Some(utc(2024, 1, 10, 0, 0)));
    }

    #[test]
    fn dst_new_york() {
        // spring forward 2024-03-10: 02:30 local does not exist -> skipped to the next day
        let s = CronSchedule::parse("30 2 * * *", Some("America/New_York")).unwrap();
        let n = s.next_after(utc(2024, 3, 9, 12, 0)).unwrap();
        assert_eq!(n, utc(2024, 3, 11, 6, 30), "02:30 EDT on the 11th");
        // fall back 2024-11-03: 01:30 local happens twice -> fires once, at the first (EDT) occurrence
        let s = CronSchedule::parse("30 1 * * *", Some("America/New_York")).unwrap();
        let first = s.next_after(utc(2024, 11, 2, 12, 0)).unwrap();
        assert_eq!(first, utc(2024, 11, 3, 5, 30));
        let second = s.next_after(first).unwrap();
        assert_eq!(second, utc(2024, 11, 4, 6, 30), "the repeated 01:30 EST is skipped");
        // strictly after, across the transition: after 01:00 EDT the repeated 01:00 EST is skipped,
        // the next fire is 02:00 EST
        let s = CronSchedule::parse("0 * * * *", Some("America/New_York")).unwrap();
        assert_eq!(s.next_after(utc(2024, 11, 3, 5, 0)), Some(utc(2024, 11, 3, 7, 0)));
        assert_eq!(s.next_after(utc(2024, 11, 3, 4, 30)), Some(utc(2024, 11, 3, 5, 0)));
    }

    #[test]
    fn end_time_and_enabled() {
        let now = utc(2024, 1, 1, 10, 0);
        let mut c = CronRow {
            cron_id: Uuid::nil(),
            assistant_id: Uuid::nil(),
            thread_id: None,
            schedule: "*/10 * * * *".into(),
            timezone: None,
            end_time: None,
            enabled: true,
            payload: Value::Null,
            metadata: Value::Null,
            on_run_completed: None,
            user_id: None,
            next_run_date: None,
            created_at: now,
            updated_at: now,
        };
        assert_eq!(next_run_date(&c, now), Some(utc(2024, 1, 1, 10, 10)));
        c.end_time = Some(utc(2024, 1, 1, 10, 10));
        assert_eq!(next_run_date(&c, now), None, "next instant >= end_time");
        c.end_time = None;
        c.enabled = false;
        assert_eq!(next_run_date(&c, now), None);
    }
}
