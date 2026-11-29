//! Teams: run several agents as one unit, in sequence ([`SequentialAgent`]), in parallel
//! ([`ParallelAgent`]), in a loop ([`LoopAgent`]), as a conversation ([`GroupChat`]), or through a
//! routing decision ([`RouterAgent`], [`Supervisor`]).
//!
//! A team shares one [`Runner`] (its hooks, usage limits and budget cover every member; hooks of an
//! enclosing run are inherited), sums usage, records step paths and emits team events.
//!
//! **Nested teams.** A member is a [`Member`]: an [`Agent`] or another team (`SequentialAgent`,
//! `ParallelAgent`, `LoopAgent`, `GroupChat`, `RouterAgent`, `Supervisor`; anything that converts
//! `Into<Member>`, built with `Team::with_members(..)` / `LoopAgent::with_member(..)`; `new(.., Vec<Agent>)`
//! stays as it was). A nested team without its own `runner(..)` uses its parent's, so one runner's
//! limits cover the tree, and the whole-team `timeout` is one shared deadline. Step paths are
//! `/`-joined (`1/0` is member 0 of the team at member 1), a nested team's result is a
//! [`TeamStep`] whose `result` is a summary (output, usage, status; no transcript) and whose
//! `nested` field holds the full [`TeamResult`]. A pause anywhere in the tree yields one signed
//! [`TeamInterruption`] at the top: the paused agents sit in `pending` under their full path, the
//! prompts of the paused nested teams in `nested_prompts`, and `resume` on the top team continues
//! them with decisions keyed `1/0:call_id`. The
//! `timeout` of a [`RunConfig`] bounds the whole team, and a cancelled token stops running members
//! and starts no more.
//!
//! **Approvals.** When a member pauses, the team stops scheduling new members, lets running ones
//! finish and returns `Paused` with a [`TeamInterruption`]: the team's prompt, the finished
//! members' outputs and usage and the paused members' [`RunInterruption`]s, signed with the runner's
//! approval secret (and saved in its approval store) like a single run's interruption. Persist it
//! as JSON, review it, and continue with `resume(&interruption, decisions)`: decisions are keyed
//! `"path:call_id"` (see [`TeamInterruption::pending_calls`]), finished members are never run
//! again, the team continues where it stopped and may pause again. [`RouterAgent`] and
//! [`Supervisor`] also pause and resume this way.
//!
//! **Events.** `run` returns `Err` when a member fails, so the events of a failed team are not in a
//! result; use `run_collect` (the events and the result together) or `stream` (events as they
//! happen, member events tagged with `team`, `member` and `member_path`, then the error) to keep
//! them.

/// The `Drive` methods every team implements the same way (fields `name`, `description`,
/// `runner`, `runner_set`).
macro_rules! drive_basics {
    () => {
        fn team_name(&self) -> String {
            self.name.clone()
        }
        fn team_description(&self) -> String {
            self.description.clone()
        }
        fn team_runner(&self) -> &Runner {
            &self.runner
        }
        fn own_runner(&self) -> Option<&Runner> {
            self.runner_set.then_some(&self.runner)
        }
    };
}
mod envelope;
mod group_chat;
mod member;

pub use member::{Member, TeamKind};

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::ops::Deref;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::stream::BoxStream;
use nexura_core::{Message, NexuraError, Result, ToolOutput, ToolSpec, Usage};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};

pub use envelope::{TeamDone, TeamInterruption};
pub use group_chat::{max_turns, text_mention, termination_fn, GroupChat, GroupChatTurn, MaxTurns, SpeakerSelection, TerminationCondition, Termination, TextMention};

use crate::agent::Agent;
use crate::context::RunContext;
use crate::events::{RunEvent, RunEventType};
use crate::interruption::{Approval, ApproveSpec, Decisions, Provenance, RunInterruption};
use crate::json_schema::json_dumps_py;
use crate::runner::{Input, InputPart, RunConfig, RunResult, RunStatus, Runner, Start};
use crate::tool::{AgentTool, RunTool};

/// Team outcome status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeamStatus {
    /// All scheduled members finished.
    Completed,
    /// A member is waiting for a human decision; see [`TeamResult::interruption`].
    Paused,
    /// The cancellation token fired. Nothing is raised and a cancelled team cannot be resumed.
    Cancelled,
}

/// One member run inside a team.
#[derive(Debug, Clone)]
pub struct TeamStep {
    /// Position: `"0"`, `"1"` ... for sequences and parallel teams, `"iter-2"` for a loop,
    /// `"turn-3:Writer"` / `"select-3"` for a group chat, `"select-1"` / `"turn-1:<name>"` for
    /// routing (`"0"`, or `"0:<name>"` when the routed member is a team); a member of a nested
    /// team has the full path from the top team: `"1/0"`, `"2/turn-1:Writer"`. After a resume, finished steps are rebuilt from the saved output and usage only
    /// (no transcript or events).
    pub path: String,
    /// Member agent name.
    pub member: String,
    /// The member's result. For a nested team this is a summary built from its [`TeamResult`]
    /// (`output`, `final_output`, `usage`, `status`; no transcript, events or interruption).
    pub result: RunResult,
    /// The full result when the member is a nested team (`None` for an agent and for a team
    /// that finished before a pause and was restored from the saved output).
    pub nested: Option<Box<TeamResult>>,
}

impl TeamStep {
    pub(crate) fn new(path: String, member: String, result: RunResult) -> Self {
        Self { path, member, result, nested: None }
    }
}

/// Result of a team run.
#[derive(Debug, Clone)]
pub struct TeamResult {
    /// Team name.
    pub name: String,
    /// Status.
    pub status: TeamStatus,
    /// Output of the last member (a JSON string for text agents); a [`ParallelAgent`] gives an
    /// object `{member name: output}` or its `combine` value.
    pub output: Value,
    /// Every member run, in order.
    pub steps: Vec<TeamStep>,
    /// Usage summed over all steps.
    pub usage: Usage,
    /// Paused members: `(step path, interruption)`. Each can also be resumed on its own with
    /// `Runner::resume`.
    pub pending: Vec<(String, RunInterruption)>,
    /// The signed whole-team envelope when `status` is `Paused`: resume it with `resume`.
    pub interruption: Option<TeamInterruption>,
    /// Why a [`GroupChat`], router or supervisor ended (`"max_turns"`, `"text_mention('DONE')"`,
    /// `"finish"`, `"routed:Billing"`, ...); `None` for other teams.
    pub stop_reason: Option<String>,
    /// Team events (`team_started`, `member_started`, `member_completed`, `team_completed`...).
    pub events: Vec<RunEvent>,
}

impl TeamResult {
    /// The output as text (strings as is, other values as JSON).
    pub fn final_output(&self) -> String {
        text_of(&self.output)
    }
}

/// A team run's result and its team-level events, which survive a failure.
#[derive(Debug)]
pub struct TeamRunOutcome {
    /// The result, or the error of the failing member (the team emitted `team_failed`).
    pub result: Result<TeamResult>,
    /// Team events in order (`team_started`, ..., `team_failed` / `team_completed` / `team_paused`).
    pub events: Vec<RunEvent>,
}

// ------------------------------------------------------------------ helpers

pub(crate) fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => json_dumps_py(other),
    }
}

fn output_of(r: &RunResult) -> Value {
    if r.output.is_null() {
        Value::String(r.final_output.clone())
    } else {
        r.output.clone()
    }
}

/// The text of a prompt (message contents and text parts joined by newlines).
fn prompt_text(p: &Input) -> String {
    match p {
        Input::Text(t) => t.clone(),
        Input::Messages(ms) => ms.iter().filter_map(|m| m.content.clone()).collect::<Vec<_>>().join("\n"),
        Input::Parts(parts) => parts.iter().filter_map(|p| if let InputPart::Text(t) = p { Some(t.clone()) } else { None }).collect::<Vec<_>>().join("\n"),
    }
}

fn restored(path: &str, d: &TeamDone) -> RunResult {
    RunResult {
        run_id: format!("restored:{path}"),
        final_output: d.text.clone(),
        messages: Vec::new(),
        events: Vec::new(),
        usage: d.usage.clone(),
        tool_calls_count: 0,
        turns_count: 0,
        duration_seconds: 0.0,
        status: RunStatus::Completed,
        output: d.output.clone(),
        interruption: None,
        last_agent: None,
        agent_path: Vec::new(),
        state: Map::new(),
        usage_by_agent: BTreeMap::new(),
        usage_by_model: BTreeMap::new(),
        tags: Vec::new(),
    }
}

fn status_name(s: RunStatus) -> &'static str {
    match s {
        RunStatus::Completed => "completed",
        RunStatus::Paused => "paused",
        RunStatus::Cancelled => "cancelled",
        RunStatus::Failed => "failed",
    }
}

fn error_text(e: &NexuraError) -> String {
    crate::runner::redact(&e.to_string())
}

// ------------------------------------------------------------------ run context

struct MemberResume {
    interruption: RunInterruption,
    decisions: Decisions,
}

/// State shared by every member of one team run (or resume), nested teams included.
pub(crate) struct Shared {
    cfg: RunConfig,
    started: Instant,
    timeout: Option<Duration>,
    pub(crate) done: HashMap<String, TeamDone>,
    resumes: HashMap<String, MemberResume>,
    /// Prompts of paused nested teams by path (they continue with their own input).
    prompts: BTreeMap<String, Input>,
    usage: Mutex<Usage>,
    events: Mutex<Vec<RunEvent>>,
    tx: Option<UnboundedSender<RunEvent>>,
    run_id: String,
    /// Full results of nested teams by path, until `finish` attaches them to their steps.
    nested: Mutex<HashMap<String, TeamResult>>,
}

/// The view of one team inside a run: the shared state plus where this team sits (`prefix`, its
/// path from the top team), the runner that runs its members and its name.
pub(crate) struct Cx {
    shared: Arc<Shared>,
    runner: Runner,
    prefix: String,
    team: String,
}

impl Deref for Cx {
    type Target = Shared;
    fn deref(&self) -> &Shared {
        &self.shared
    }
}

/// `"1/0"` -> `["1", "0"]`; the empty path is no segments.
fn segments(path: &str) -> Vec<String> {
    if path.is_empty() {
        Vec::new()
    } else {
        path.split('/').map(str::to_string).collect()
    }
}

impl Cx {
    /// The full path of a member of this team.
    pub(crate) fn path(&self, segment: &str) -> String {
        if self.prefix.is_empty() {
            segment.to_string()
        } else {
            format!("{}/{segment}", self.prefix)
        }
    }

    /// The view for a nested team found at `path`.
    fn scoped(&self, path: &str, runner: Runner, team: String) -> Cx {
        Cx { shared: self.shared.clone(), runner, prefix: path.to_string(), team }
    }

    fn emit(&self, kind: RunEventType, mut data: Map<String, Value>) {
        data.entry("member_path".to_string()).or_insert_with(|| json!(segments(&self.prefix)));
        let ev = RunEvent::new(kind, self.run_id.clone(), data);
        if let Some(tx) = &self.tx {
            let _ = tx.send(ev.clone());
        }
        self.events.lock().push(ev);
    }

    fn remaining(&self) -> Result<Option<Duration>> {
        let Some(t) = self.timeout else { return Ok(None) };
        let elapsed = self.started.elapsed();
        if elapsed >= t {
            return Err(NexuraError::ModelTimeout);
        }
        Ok(Some(t - elapsed))
    }

    /// True when `path` (or a member below it) is being resumed.
    fn resuming(&self, path: &str) -> bool {
        self.resumes.keys().any(|p| p == path || p.strip_prefix(path).is_some_and(|rest| rest.starts_with('/')))
    }

    /// True when the member still needs a prompt (it neither finished before a pause nor is resumed).
    pub(crate) fn needs_prompt(&self, path: &str) -> bool {
        !self.done.contains_key(path) && !self.resuming(path)
    }

    fn cancelled(&self) -> bool {
        self.cfg.exec.cancel.is_cancelled()
    }

    /// Run (or resume, or restore) one member at its full `path`.
    pub(crate) async fn run_member(&self, member: &Member, path: &str, prompt: Option<Input>) -> Result<RunResult> {
        let tags = |extra: &[(&str, Value)]| {
            let mut m = crate::data! {"team" => self.team.clone(), "member" => member.name(), "path" => path, "member_path" => json!(segments(path))};
            for (k, v) in extra {
                m.insert((*k).to_string(), v.clone());
            }
            m
        };
        if let Some(done) = self.done.get(path) {
            let r = restored(path, done);
            self.emit(RunEventType::MemberCompleted, tags(&[("status", json!("completed")), ("restored", json!(true))]));
            return Ok(r);
        }
        self.emit(RunEventType::MemberStarted, tags(&[]));
        let started = match member {
            Member::Agent(agent) => self.run_started(agent, path, prompt).await,
            Member::Team(t) => self.run_nested(&t.node, path, prompt).await,
        };
        match started {
            Ok(r) => {
                self.emit(RunEventType::MemberCompleted, tags(&[("status", json!(status_name(r.status)))]));
                Ok(r)
            }
            Err(e) => {
                self.emit(RunEventType::MemberFailed, tags(&[("error", json!(error_text(&e))), ("error_type", json!(crate::runner::error_type_name(&e)))]));
                Err(e)
            }
        }
    }

    /// Drive a nested team: its own prompt (saved in `nested_prompts` when it is being resumed),
    /// its own runner when it has one, the shared state and deadline.
    async fn run_nested(&self, team: &Arc<dyn Drive>, path: &str, prompt: Option<Input>) -> Result<RunResult> {
        let prompt = if self.resuming(path) { self.prompts.get(path).cloned() } else { prompt };
        let prompt = prompt.ok_or_else(|| NexuraError::ApprovalDecision(format!("Interruption lacks the saved input of '{path}'.")))?;
        let runner = team.own_runner().cloned().unwrap_or_else(|| self.runner.clone());
        let inner = self.scoped(path, runner, team.team_name());
        let result = finish(team.as_ref(), &inner, &prompt, true).await?;
        let summary = summary_of(path, &result);
        self.nested.lock().insert(path.to_string(), result);
        Ok(summary)
    }

    async fn run_started(&self, agent: &Agent, path: &str, prompt: Option<Input>) -> Result<RunResult> {
        let mut cfg = self.cfg.clone();
        if let Some(rem) = self.remaining()? {
            cfg.timeout = Some(rem);
        }
        let start = match self.resumes.get(path) {
            Some(r) => Start::Resume { interruption: Box::new(r.interruption.clone()), decisions: r.decisions.clone() },
            None => Start::Fresh(prompt.ok_or_else(|| NexuraError::ApprovalDecision(format!("Interruption lacks the saved input of '{path}'.")))?),
        };
        let (mtx, mut mrx) = unbounded_channel::<RunEvent>();
        let sink = self.tx.clone();
        let (team, member, path_owned) = (self.team.clone(), agent.name(), path.to_string());
        // member events are passed on as they happen, tagged for the team stream
        let forward = async move {
            let mut all = Vec::new();
            while let Some(ev) = mrx.recv().await {
                if let Some(s) = &sink {
                    let mut tagged = ev.clone();
                    tagged.data.insert("team".into(), json!(team));
                    tagged.data.insert("member".into(), json!(member));
                    tagged.data.insert("member_path".into(), json!(segments(&path_owned)));
                    let _ = s.send(tagged);
                }
                all.push(ev);
            }
            all
        };
        let (res, events) = tokio::join!(self.runner.drive_into(agent, start, cfg, mtx), forward);
        let mut r = res?;
        r.events = events;
        // token limits cover the whole team: check the running total of every sub-run
        let total = {
            let mut u = self.usage.lock();
            *u = u.add(Some(&r.usage));
            u.clone()
        };
        if let Some(l) = &self.runner.inner.usage_limits {
            l.check(0, &total)?;
        }
        Ok(r)
    }
}

/// What a nested team's result looks like to the team above it: output, usage and status only.
fn summary_of(path: &str, r: &TeamResult) -> RunResult {
    let mut s = restored(path, &TeamDone { member: r.name.clone(), text: r.final_output(), output: r.output.clone(), usage: r.usage.clone() });
    s.run_id = format!("team:{path}");
    s.status = match r.status {
        TeamStatus::Completed => RunStatus::Completed,
        TeamStatus::Paused => RunStatus::Paused,
        TeamStatus::Cancelled => RunStatus::Cancelled,
    };
    s
}

/// What a team's `drive` found.
pub(crate) struct Outcome {
    status: TeamStatus,
    output: Value,
    steps: Vec<TeamStep>,
    stop_reason: Option<String>,
}

impl Outcome {
    fn completed(steps: Vec<TeamStep>, output: Value) -> Self {
        Self { status: TeamStatus::Completed, output, steps, stop_reason: None }
    }
    fn cancelled(steps: Vec<TeamStep>) -> Self {
        Self { status: TeamStatus::Cancelled, output: Value::Null, steps, stop_reason: None }
    }
    fn paused(steps: Vec<TeamStep>) -> Self {
        let output = steps.iter().rev().find(|s| s.result.status != RunStatus::Paused).map(|s| output_of(&s.result)).unwrap_or(Value::Null);
        Self { status: TeamStatus::Paused, output, steps, stop_reason: None }
    }
    fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.stop_reason = Some(reason.into());
        self
    }
    /// Pause, cancel or go on: the early exit shared by every team after a member ran.
    fn stop_after(steps: &[TeamStep], status: RunStatus) -> Option<fn(Vec<TeamStep>) -> Outcome> {
        let _ = steps;
        match status {
            RunStatus::Cancelled => Some(Outcome::cancelled),
            RunStatus::Paused => Some(Outcome::paused),
            _ => None,
        }
    }
}

/// The part of a team that differs: how it schedules members.
#[async_trait]
pub(crate) trait Drive: Send + Sync {
    fn team_name(&self) -> String;
    fn team_description(&self) -> String;
    fn team_runner(&self) -> &Runner;
    /// The runner given with `.runner(..)`, if any (a nested team without one uses its parent's).
    fn own_runner(&self) -> Option<&Runner>;
    /// What kind of team this is.
    fn kind(&self) -> TeamKind;
    /// The members, in declaration order (a router or supervisor's manager is not one).
    fn members(&self) -> Vec<Member>;
    /// The member one path segment points at (`hint` is the name of the agent that paused at the
    /// end of the path; it only matters for the last segment).
    fn child(&self, segment: &str, hint: &str) -> Option<Member>;
    /// Run (or continue) the team.
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome>;
}

/// Walk a `/`-joined path from `team` to the member it points at.
fn resolve_path(team: &dyn Drive, path: &str, hint: &str) -> Option<Member> {
    let mut segs = path.split('/').peekable();
    let mut node = team.child(segs.next()?, if segs.peek().is_none() { hint } else { "" })?;
    while let Some(seg) = segs.next() {
        let Member::Team(t) = &node else { return None };
        let next = t.node.child(seg, if segs.peek().is_none() { hint } else { "" })?;
        node = next;
    }
    Some(node)
}

pub(crate) enum TeamStart {
    Run(Input),
    Resume(Box<TeamInterruption>, Decisions),
}

fn prefix_of<'a>(path: &str, key: &'a str) -> Option<&'a str> {
    key.strip_prefix(path).and_then(|r| r.strip_prefix(':'))
}

/// Check a whole-team resume and split it into one set of decisions per paused member.
async fn plan_resume(team: &dyn Drive, i: &TeamInterruption, decisions: Decisions) -> Result<HashMap<String, MemberResume>> {
    let deny = |m: String| NexuraError::ApprovalDecision(m);
    if i.team != team.team_name() {
        return Err(deny(format!("Interruption belongs to team '{}', not '{}'.", i.team, team.team_name())));
    }
    i.check_expiry()?;
    let runner = team.team_runner().clone();
    let inner = &runner.inner;
    let payload = i.canonical_payload()?;
    let mut authenticated = false;
    if let Some(secret) = &inner.signing_secret {
        if !i.verify_signature(secret) {
            return Err(deny("Invalid team interruption signature; refusing tampered approval.".into()));
        }
        authenticated = true;
    }
    if let Some(store) = &inner.approval_store {
        if store.load_approval(&i.interruption_id).await?.as_deref() != Some(payload.as_str()) {
            return Err(deny("Stored team interruption differs or is missing; refusing resume.".into()));
        }
        authenticated = true;
    }
    if !authenticated && i.trusted_payload.0.as_deref() == Some(payload.as_str()) {
        authenticated = true;
    }
    if !authenticated {
        return Err(deny("Team interruption requires a signed/stored full envelope; reviewed action digests alone do not authenticate team state.".into()));
    }
    // every pending call needs exactly one decision, checked before anything is consumed or run
    let digests = i.pending_digests()?;
    let keys: Vec<String> = digests.keys().cloned().collect();
    let approved_keys: Vec<String> = match &decisions.approve {
        ApproveSpec::None => Vec::new(),
        ApproveSpec::All => keys.iter().filter(|k| !decisions.reject.contains_key(*k) && !decisions.answers.contains_key(*k) && !decisions.outcomes.contains_key(*k)).cloned().collect(),
        ApproveSpec::Ids(ids) => ids.clone(),
        ApproveSpec::Map(m) => m.keys().cloned().collect(),
    };
    let decided: Vec<&String> = approved_keys.iter().chain(decisions.reject.keys()).chain(decisions.answers.keys()).chain(decisions.outcomes.keys()).collect();
    let mut unknown: Vec<&&String> = decided.iter().filter(|k| !digests.contains_key(k.as_str())).collect();
    unknown.sort();
    if !unknown.is_empty() {
        return Err(NexuraError::Validation(format!("Decisions for unknown pending calls: {unknown:?}.")));
    }
    let mut both: Vec<&String> = approved_keys.iter().filter(|k| decisions.reject.contains_key(*k)).collect();
    both.sort();
    if !both.is_empty() {
        return Err(NexuraError::Validation(format!("Calls both approved and rejected: {both:?}.")));
    }
    let missing: Vec<&String> = keys.iter().filter(|k| !decided.contains(k)).collect();
    if !missing.is_empty() {
        return Err(NexuraError::Validation(format!("Approve or reject every pending tool call; missing: {missing:?}.")));
    }
    // split by member
    let mut plan = HashMap::new();
    for (path, member_intr) in &i.pending {
        let ok = matches!(resolve_path(team, path, &member_intr.agent_name), Some(Member::Agent(a)) if a.name() == member_intr.agent_name);
        if !ok {
            return Err(deny(format!("Interruption path '{path}' does not match an agent of team '{}'.", i.team)));
        }
        // the verified whole-team envelope authenticates these exact member payloads
        let mut member_intr = member_intr.clone();
        member_intr.trusted_payload = Provenance(Some(member_intr.canonical_payload()?));
        let approve = match &decisions.approve {
            ApproveSpec::None => ApproveSpec::None,
            ApproveSpec::All => ApproveSpec::All,
            ApproveSpec::Ids(ids) => ApproveSpec::Ids(ids.iter().filter_map(|k| prefix_of(path, k).map(str::to_string)).collect()),
            ApproveSpec::Map(m) => ApproveSpec::Map(m.iter().filter_map(|(k, v)| prefix_of(path, k).map(|id| (id.to_string(), v.clone()))).collect::<BTreeMap<String, Approval>>()),
        };
        let strip = |m: &BTreeMap<String, String>| m.iter().filter_map(|(k, v)| prefix_of(path, k).map(|id| (id.to_string(), v.clone()))).collect::<BTreeMap<String, String>>();
        let member_decisions = Decisions {
            approve,
            reject: strip(&decisions.reject),
            answers: strip(&decisions.answers),
            outcomes: decisions.outcomes.iter().filter_map(|(k, v)| prefix_of(path, k).map(|id| (id.to_string(), v.clone()))).collect(),
            actor: decisions.actor.clone(),
        };
        plan.insert(path.clone(), MemberResume { interruption: member_intr, decisions: member_decisions });
    }
    // single use
    if let Some(store) = &inner.approval_store {
        if !matches!(store.consume_approval(&i.interruption_id, &payload).await, Ok(true)) {
            return Err(deny("Team interruption already consumed or expired; refusing replay.".into()));
        }
    }
    Ok(plan)
}

/// Sign and remember a paused team's envelope (approval store, in-process provenance).
async fn seal(runner: &Runner, i: &mut TeamInterruption) -> Result<()> {
    i.expires_at = i.pending.values().map(|p| p.expires_at).fold(f64::INFINITY, f64::min);
    if !i.expires_at.is_finite() {
        i.expires_at = 0.0;
    }
    if let Some(secret) = &runner.inner.signing_secret {
        i.signature = Some(i.sign_with(secret)?);
    }
    let payload = i.canonical_payload()?;
    i.trusted_payload = Provenance(Some(payload.clone()));
    if let Some(store) = &runner.inner.approval_store {
        store.save_approval(&i.interruption_id, &payload, i.expires_at).await?;
    }
    Ok(())
}

fn sum_usage(steps: &[TeamStep]) -> Usage {
    steps.iter().fold(Usage::default(), |acc, s| acc.add(Some(&s.result.usage)))
}

/// Run or resume a team; the team's events are returned even when it fails.
pub(crate) async fn execute(team: &dyn Drive, start: TeamStart, cfg: RunConfig, tx: Option<UnboundedSender<RunEvent>>) -> TeamRunOutcome {
    let runner = team.team_runner().clone();
    let (prompt, done, resumes, prompts) = match start {
        TeamStart::Run(p) => (p, HashMap::new(), HashMap::new(), BTreeMap::new()),
        TeamStart::Resume(i, decisions) => match plan_resume(team, &i, decisions).await {
            Ok(plan) => (i.prompt.clone(), i.completed.clone().into_iter().collect(), plan, i.nested_prompts.clone()),
            Err(e) => return TeamRunOutcome { result: Err(e), events: Vec::new() },
        },
    };
    let mut usage = Usage::default();
    for d in done.values() {
        usage = usage.add(Some(&d.usage));
    }
    let name = team.team_name();
    let shared = Arc::new(Shared {
        timeout: cfg.timeout,
        cfg,
        started: Instant::now(),
        done,
        resumes,
        prompts,
        usage: Mutex::new(usage),
        events: Mutex::new(Vec::new()),
        tx,
        run_id: format!("team:{}", uuid::Uuid::new_v4()),
        nested: Mutex::new(HashMap::new()),
    });
    let cx = Cx { shared, runner, prefix: String::new(), team: name.clone() };
    let result = finish(team, &cx, &prompt, false).await;
    let events = std::mem::take(&mut *cx.events.lock());
    TeamRunOutcome { result: result.map(|mut r| {
        r.events = events.clone();
        r
    }), events }
}

/// Drive `team` in `cx` and turn what it found into a [`TeamResult`]. The top team (`nested` is
/// false) seals its interruption (signature, approval store); a nested team's envelope stays
/// unsealed, its paused members being merged into the top team's.
async fn finish(team: &dyn Drive, cx: &Cx, prompt: &Input, nested: bool) -> Result<TeamResult> {
    let name = team.team_name();
    let name = name.as_str();
    cx.emit(RunEventType::TeamStarted, crate::data! {"team" => name});
    let mut outcome = match team.drive(prompt, cx).await {
        Ok(o) => o,
        Err(e) => {
            cx.emit(RunEventType::TeamFailed, crate::data! {"team" => name, "error" => error_text(&e), "error_type" => crate::runner::error_type_name(&e)});
            return Err(e);
        }
    };
    for step in &mut outcome.steps {
        step.nested = cx.nested.lock().remove(&step.path).map(Box::new);
    }
    let usage = sum_usage(&outcome.steps);
    let mut pending: Vec<(String, RunInterruption)> = Vec::new();
    let mut interruption = None;
    if outcome.status == TeamStatus::Paused {
        let mut completed = BTreeMap::new();
        let mut pend = BTreeMap::new();
        let mut nested_prompts = BTreeMap::new();
        for s in &outcome.steps {
            let paused_without = |cx: &Cx| {
                let e = NexuraError::ApprovalDecision(format!("'{}' paused without an interruption.", s.member));
                cx.emit(RunEventType::TeamFailed, crate::data! {"team" => name, "error" => error_text(&e), "error_type" => "ApprovalDecisionError"});
                e
            };
            if s.result.status == RunStatus::Paused {
                if let Some(inner) = s.nested.as_ref() {
                    // a paused nested team: its finished and paused members (full paths) and its
                    // own prompt move up into this team's envelope
                    let Some(ti) = inner.interruption.as_ref() else { return Err(paused_without(cx)) };
                    completed.extend(ti.completed.clone());
                    pend.extend(ti.pending.clone());
                    nested_prompts.extend(ti.nested_prompts.clone());
                    nested_prompts.insert(s.path.clone(), ti.prompt.clone());
                    pending.extend(inner.pending.clone());
                } else {
                    let Some(i) = s.result.interruption.clone() else { return Err(paused_without(cx)) };
                    pending.push((s.path.clone(), i.clone()));
                    pend.insert(s.path.clone(), i);
                }
            } else {
                let output = output_of(&s.result);
                completed.insert(s.path.clone(), TeamDone { member: s.member.clone(), text: text_of(&output), output, usage: s.result.usage.clone() });
            }
        }
        let mut ti = TeamInterruption {
            team: name.to_string(),
            prompt: prompt.clone(),
            completed,
            pending: pend,
            nested_prompts,
            interruption_id: format!("team:{}", uuid::Uuid::new_v4()),
            expires_at: 0.0,
            signature: None,
            trusted_payload: Provenance(None),
        };
        if nested {
            ti.expires_at = ti.pending.values().map(|p| p.expires_at).fold(f64::INFINITY, f64::min);
        } else if let Err(e) = seal(&cx.runner, &mut ti).await {
            cx.emit(RunEventType::TeamFailed, crate::data! {"team" => name, "error" => error_text(&e), "error_type" => crate::runner::error_type_name(&e)});
            return Err(e);
        }
        interruption = Some(ti);
    }
    let kind = if outcome.status == TeamStatus::Paused { RunEventType::TeamPaused } else { RunEventType::TeamCompleted };
    let mut data = crate::data! {"team" => name, "status" => format!("{:?}", outcome.status).to_lowercase(), "output" => outcome.output.clone(), "usage" => usage.clone(), "stop_reason" => outcome.stop_reason.clone()};
    if let (Some(i), false) = (&interruption, nested) {
        if let Ok(v) = i.to_value() {
            data.insert("interruption".into(), v);
        }
    }
    cx.emit(kind, data);
    Ok(TeamResult { name: name.to_string(), status: outcome.status, output: outcome.output, steps: outcome.steps, usage, pending, interruption, stop_reason: outcome.stop_reason, events: Vec::new() })
}

/// A stream of events from a team future that sends them on `tx`; the error (if any) comes last.
fn event_stream<F, Fut>(make: F) -> BoxStream<'static, Result<RunEvent>>
where
    F: FnOnce(UnboundedSender<RunEvent>) -> Fut,
    Fut: Future<Output = Result<()>> + Send + 'static,
{
    let (tx, mut rx) = unbounded_channel::<RunEvent>();
    let mut fut: Pin<Box<dyn Future<Output = Result<()>> + Send>> = Box::pin(make(tx));
    let mut outcome: Option<Result<()>> = None;
    let mut fut_done = false;
    let mut finished = false;
    Box::pin(futures::stream::poll_fn(move |cx| loop {
        if let Poll::Ready(Some(ev)) = rx.poll_recv(cx) {
            return Poll::Ready(Some(Ok(ev)));
        }
        if !fut_done {
            match fut.as_mut().poll(cx) {
                Poll::Ready(r) => {
                    fut_done = true;
                    outcome = Some(r);
                    continue;
                }
                Poll::Pending => return Poll::Pending,
            }
        }
        return match rx.poll_recv(cx) {
            Poll::Ready(Some(ev)) => Poll::Ready(Some(Ok(ev))),
            _ => {
                if finished {
                    Poll::Ready(None)
                } else {
                    finished = true;
                    match outcome.take() {
                        Some(Err(e)) => Poll::Ready(Some(Err(e))),
                        _ => Poll::Ready(None),
                    }
                }
            }
        };
    }))
}

struct TeamTool<T> {
    team: T,
    name: String,
    description: String,
}

#[async_trait]
impl<T: Drive + Clone + 'static> RunTool for TeamTool<T> {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            self.name.clone(),
            self.description.clone(),
            json!({"type":"object","properties":{"request":{"type":"string","description":"What to ask the team."}},"required":["request"]}),
        )
    }
    fn origin(&self) -> String {
        format!("team:{}", self.team.team_name())
    }
    async fn call(&self, arguments: Value, ctx: &RunContext) -> Result<ToolOutput> {
        let request = arguments.get("request").and_then(Value::as_str).unwrap_or_default().to_string();
        let cfg = RunConfig { deps: ctx.deps_arc(), exec: ctx.exec.child(), ..Default::default() };
        let result = execute(&self.team, TeamStart::Run(Input::Text(request)), cfg, None).await.result?;
        ctx.add_usage(result.usage.clone());
        match result.status {
            TeamStatus::Paused => {
                let names: Vec<String> = result.interruption.as_ref().map(|i| i.pending_calls().into_iter().map(|(_, c)| c.name).collect()).unwrap_or_default();
                Err(NexuraError::ToolExecution {
                    tool: self.name.clone(),
                    message: format!(
                        "Team '{}' stopped before {}: these actions need human approval, which cannot be given inside another agent's tool call. Nothing after the pause ran.",
                        self.team.team_name(),
                        names.join(", ")
                    ),
                })
            }
            TeamStatus::Cancelled => Err(NexuraError::Cancelled),
            TeamStatus::Completed => Ok(ToolOutput::json(result.output)),
        }
    }
}

fn team_as_tool<T: Drive + Clone + 'static>(team: &T, name: Option<&str>, description: Option<&str>, own_description: &str) -> AgentTool {
    let tool_name = name.map(str::to_string).unwrap_or_else(|| team.team_name().to_lowercase().replace(' ', "_"));
    let desc = description.map(str::to_string).unwrap_or_else(|| if own_description.is_empty() { format!("Ask the {} team.", team.team_name()) } else { own_description.to_string() });
    let origin = format!("team:{}", team.team_name());
    AgentTool::from_run_tool(Arc::new(TeamTool { team: team.clone(), name: tool_name, description: desc })).origin(origin)
}

/// The public run / resume / stream / `as_tool` methods every team has.
macro_rules! team_api {
    ($t:ty) => {
        impl $t {
            /// Run the team to completion, or until a member needs approval. A failing member
            /// stops the team and its error is returned (use [`run_collect`](Self::run_collect)
            /// to keep the team events of a failed run).
            pub async fn run(&self, prompt: impl Into<Input>) -> Result<TeamResult> {
                self.run_with(prompt, RunConfig::default()).await
            }
            /// Run with per-run options: `timeout` bounds the whole team, `exec` carries the
            /// cancellation token (a cancelled team returns `Cancelled`, nothing is raised),
            /// `deps` reach every member.
            pub async fn run_with(&self, prompt: impl Into<Input>, cfg: RunConfig) -> Result<TeamResult> {
                self.run_collect(prompt, cfg).await.result
            }
            /// Run and return the result together with the team events, also when it fails.
            pub async fn run_collect(&self, prompt: impl Into<Input>, cfg: RunConfig) -> TeamRunOutcome {
                execute(self, TeamStart::Run(prompt.into()), cfg, None).await
            }
            /// Run and stream events as they happen: `team_started`, per member `member_started`,
            /// the member's own events (tagged with `team`, `member`, `member_path`) and
            /// `member_completed`, and last `team_completed` / `team_paused` (with `output`,
            /// `usage` and, when paused, the `interruption` JSON). If a member fails,
            /// `team_failed` is yielded and then the error. Dropping the stream cancels the run.
            pub fn stream(&self, prompt: impl Into<Input>, cfg: RunConfig) -> BoxStream<'static, Result<RunEvent>> {
                let team = self.clone();
                let prompt = prompt.into();
                event_stream(move |tx| async move { execute(&team, TeamStart::Run(prompt), cfg, Some(tx)).await.result.map(|_| ()) })
            }
            /// Continue a paused team once every pending tool call has a decision. Decisions are
            /// keyed `"path:call_id"` (see [`TeamInterruption::pending_calls`]). Finished members
            /// are not run again; the team may pause again.
            pub async fn resume(&self, interruption: &TeamInterruption, decisions: Decisions) -> Result<TeamResult> {
                self.resume_collect(interruption, decisions, RunConfig::default()).await.result
            }
            /// [`resume`](Self::resume) returning the team events too, and taking per-run options.
            pub async fn resume_collect(&self, interruption: &TeamInterruption, decisions: Decisions, cfg: RunConfig) -> TeamRunOutcome {
                execute(self, TeamStart::Resume(Box::new(interruption.clone()), decisions), cfg, None).await
            }
            /// Event-stream form of [`resume`](Self::resume).
            pub fn resume_stream(&self, interruption: &TeamInterruption, decisions: Decisions, cfg: RunConfig) -> BoxStream<'static, Result<RunEvent>> {
                let team = self.clone();
                let interruption = interruption.clone();
                event_stream(move |tx| async move { execute(&team, TeamStart::Resume(Box::new(interruption), decisions), cfg, Some(tx)).await.result.map(|_| ()) })
            }
            /// Expose this team as a tool another agent can call (`{request: string}`). The team
            /// receives the caller's deps and cancellation, its usage is added to the calling run
            /// and the calling run's hooks are inherited by the members. A team cannot wait for
            /// approval inside a tool call: the tool fails and nothing after the pause ran.
            pub fn as_tool(&self, name: Option<&str>, description: Option<&str>) -> AgentTool {
                team_as_tool(self, name, description, &self.description)
            }
            /// A Mermaid `flowchart` of this team: members (agents with their tools and handoffs,
            /// nested teams as nested subgraphs), in order for sequential teams and group chats,
            /// side by side for parallel ones, a loop with its iteration cap. Static: it shows what
            /// the code allows, not one run.
            pub fn to_mermaid(&self, include_tools: bool) -> String {
                crate::diagrams::team_mermaid(self, include_tools)
            }
        }
    };
}
pub(crate) use team_api;

fn check_members(members: &[Member]) -> Result<()> {
    if members.is_empty() {
        return Err(NexuraError::Validation("A team needs at least one member.".into()));
    }
    let mut names: Vec<String> = members.iter().map(|m| m.name().to_lowercase()).collect();
    names.sort();
    names.dedup();
    if names.len() != members.len() {
        return Err(NexuraError::Validation("Team member names must be unique (case-insensitively).".into()));
    }
    Ok(())
}

fn index_member(members: &[Member], segment: &str) -> Option<Member> {
    segment.parse::<usize>().ok().and_then(|i| members.get(i)).cloned()
}

/// Members for a team constructor: agents, nested teams or both (`Vec<Agent>` works as before).
fn members_of<M: Into<Member>>(items: impl IntoIterator<Item = M>) -> Vec<Member> {
    items.into_iter().map(Into::into).collect()
}

/// Names that end up inside a step path (`turn-1:<name>`, `0:<name>`) must not contain the path
/// separator.
fn check_path_names(team: &str, members: &[Member]) -> Result<()> {
    for m in members {
        if m.name().contains('/') {
            return Err(NexuraError::Validation(format!("{team} member names cannot contain '/': '{}'.", m.name())));
        }
    }
    Ok(())
}

/// Builds the prompt of the next member from the original prompt and the previous result.
pub type HandoffFn = Arc<dyn Fn(&str, &RunResult) -> String + Send + Sync>;

// ------------------------------------------------------------------ sequential

/// Members run one after another; each member's prompt is the previous member's output.
#[derive(Clone)]
pub struct SequentialAgent {
    name: String,
    description: String,
    agents: Vec<Member>,
    runner: Runner,
    runner_set: bool,
    handoff: Option<HandoffFn>,
}

impl SequentialAgent {
    /// A pipeline of at least one agent (unique names).
    pub fn new(name: impl Into<String>, agents: Vec<Agent>) -> Result<Self> {
        Self::with_members(name, agents)
    }
    /// A pipeline of at least one member, agents or nested teams (unique names).
    pub fn with_members<M: Into<Member>>(name: impl Into<String>, agents: impl IntoIterator<Item = M>) -> Result<Self> {
        let agents = members_of(agents);
        check_members(&agents)?;
        Ok(Self { name: name.into(), description: String::new(), agents, runner: Runner::new(), runner_set: false, handoff: None })
    }
    /// Runner shared by all members (limits, hooks, stores). A nested team without its own runner
    /// uses its parent's.
    pub fn runner(mut self, r: Runner) -> Self {
        self.runner = r;
        self.runner_set = true;
        self
    }
    /// Description used when the team is exposed as a tool.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }
    /// Custom prompt for each next member: `(original prompt text, previous result)`.
    pub fn handoff(mut self, f: impl Fn(&str, &RunResult) -> String + Send + Sync + 'static) -> Self {
        self.handoff = Some(Arc::new(f));
        self
    }
}

#[async_trait]
impl Drive for SequentialAgent {
    drive_basics!();
    fn kind(&self) -> TeamKind {
        TeamKind::Sequential
    }
    fn members(&self) -> Vec<Member> {
        self.agents.clone()
    }
    fn child(&self, segment: &str, _hint: &str) -> Option<Member> {
        index_member(&self.agents, segment)
    }
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome> {
        let mut steps: Vec<TeamStep> = Vec::new();
        let mut previous: Option<RunResult> = None;
        for (i, agent) in self.agents.iter().enumerate() {
            let path = cx.path(&i.to_string());
            let member_prompt = cx.needs_prompt(&path).then(|| match (&previous, &self.handoff) {
                (None, _) => prompt.clone(),
                (Some(prev), Some(f)) => Input::Text(f(&prompt_text(prompt), prev)),
                (Some(prev), None) => Input::Text(text_of(&output_of(prev))),
            });
            let res = cx.run_member(agent, &path, member_prompt).await?;
            steps.push(TeamStep::new(path, agent.name(), res.clone()));
            if let Some(stop) = Outcome::stop_after(&steps, res.status) {
                return Ok(stop(steps));
            }
            previous = Some(res);
        }
        let out = previous.map(|p| output_of(&p)).unwrap_or(Value::Null);
        Ok(Outcome::completed(steps, out))
    }
}
team_api!(SequentialAgent);

// ------------------------------------------------------------------ router / supervisor

/// How a router or supervisor picks a member.
#[derive(Clone)]
pub enum Selector {
    /// A manager agent that answers with a member name.
    Manager(Agent),
    /// A pure function of the task text.
    Function(Arc<dyn Fn(&str) -> String + Send + Sync>),
}

fn pick(answer: &str, members: &[Member]) -> Result<Member> {
    let a = answer.trim().trim_matches(|c: char| c == '"' || c == '\'' || c == '.').to_lowercase();
    members
        .iter()
        .find(|m| m.name().to_lowercase() == a)
        .cloned()
        .ok_or_else(|| NexuraError::Validation(format!("The selector answered '{}', which is not a member ({}).", answer.trim(), members.iter().map(Member::name).collect::<Vec<_>>().join(", "))))
}

fn select_prompt(task: &str, members: &[Member], extra: &str) -> String {
    let list = members
        .iter()
        .map(|m| if m.description().is_empty() { format!("- {}", m.name()) } else { format!("- {}: {}", m.name(), m.description()) })
        .collect::<Vec<_>>()
        .join("\n");
    format!("Task:\n{task}\n\nMembers:\n{list}\n{extra}\nAnswer with only the exact name of the member to use.")
}

/// One routing decision, then the chosen member answers the original prompt.
#[derive(Clone)]
pub struct RouterAgent {
    name: String,
    description: String,
    selector: Selector,
    members: Vec<Member>,
    runner: Runner,
    runner_set: bool,
}

impl RouterAgent {
    /// Route between `members` (at least one, unique names without `/`).
    pub fn new(name: impl Into<String>, selector: Selector, members: Vec<Agent>) -> Result<Self> {
        Self::with_members(name, selector, members)
    }
    /// Route between `members`, agents or nested teams (at least one, unique names without `/`).
    pub fn with_members<M: Into<Member>>(name: impl Into<String>, selector: Selector, members: impl IntoIterator<Item = M>) -> Result<Self> {
        let members = members_of(members);
        check_members(&members)?;
        check_path_names("RouterAgent", &members)?;
        Ok(Self { name: name.into(), description: String::new(), selector, members, runner: Runner::new(), runner_set: false })
    }
    /// Shared runner (a nested router without its own uses its parent's).
    pub fn runner(mut self, r: Runner) -> Self {
        self.runner = r;
        self.runner_set = true;
        self
    }
    /// Description used when the team is exposed as a tool.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }
}

#[async_trait]
impl Drive for RouterAgent {
    drive_basics!();
    fn kind(&self) -> TeamKind {
        TeamKind::Router
    }
    fn members(&self) -> Vec<Member> {
        self.members.clone()
    }
    fn child(&self, segment: &str, hint: &str) -> Option<Member> {
        match (segment, &self.selector) {
            ("select-1", Selector::Manager(m)) => Some(Member::Agent(m.clone())),
            ("0", _) => self.members.iter().find(|m| !m.is_team() && m.name() == hint).cloned(),
            // a routed team is named in its path: its paused agents sit below it
            (s, _) => self.members.iter().find(|m| m.is_team() && s.strip_prefix("0:") == Some(m.name().as_str())).cloned(),
        }
    }
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome> {
        let mut steps: Vec<TeamStep> = Vec::new();
        let task = prompt_text(prompt);
        let choice = match &self.selector {
            Selector::Function(f) => f(&task),
            Selector::Manager(m) => {
                let path = cx.path("select-1");
                let q = cx.needs_prompt(&path).then(|| Input::Text(select_prompt(&task, &self.members, "")));
                let res = cx.run_member(&Member::Agent(m.clone()), &path, q).await?;
                steps.push(TeamStep::new(path, m.name(), res.clone()));
                if let Some(stop) = Outcome::stop_after(&steps, res.status) {
                    return Ok(stop(steps));
                }
                text_of(&output_of(&res))
            }
        };
        let member = pick(&choice, &self.members)?;
        let path = cx.path(&if member.is_team() { format!("0:{}", member.name()) } else { "0".to_string() });
        let res = cx.run_member(&member, &path, Some(prompt.clone())).await?;
        steps.push(TeamStep::new(path, member.name(), res.clone()));
        if let Some(stop) = Outcome::stop_after(&steps, res.status) {
            return Ok(stop(steps));
        }
        Ok(Outcome::completed(steps, output_of(&res)).with_reason(format!("routed:{}", member.name())))
    }
}
team_api!(RouterAgent);

/// A manager picks the next member each turn (or `FINISH`) until it finishes or `max_turns`.
/// Each member sees the task plus the conversation so far.
#[derive(Clone)]
pub struct Supervisor {
    name: String,
    description: String,
    selector: Selector,
    members: Vec<Member>,
    max_turns: usize,
    runner: Runner,
    runner_set: bool,
}

impl Supervisor {
    /// Supervise `members` (unique names without `/`) for at most `max_turns` member turns.
    pub fn new(name: impl Into<String>, selector: Selector, members: Vec<Agent>, max_turns: usize) -> Result<Self> {
        Self::with_members(name, selector, members, max_turns)
    }
    /// Supervise `members`, agents or nested teams (unique names without `/`), for at most
    /// `max_turns` member turns.
    pub fn with_members<M: Into<Member>>(name: impl Into<String>, selector: Selector, members: impl IntoIterator<Item = M>, max_turns: usize) -> Result<Self> {
        let members = members_of(members);
        check_members(&members)?;
        check_path_names("Supervisor", &members)?;
        if max_turns == 0 {
            return Err(NexuraError::Validation("max_turns must be >= 1.".into()));
        }
        Ok(Self { name: name.into(), description: String::new(), selector, members, max_turns, runner: Runner::new(), runner_set: false })
    }
    /// Shared runner (a nested supervisor without its own uses its parent's).
    pub fn runner(mut self, r: Runner) -> Self {
        self.runner = r;
        self.runner_set = true;
        self
    }
    /// Description used when the team is exposed as a tool.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }
}

fn segment_number(segment: &str, prefix: &str) -> Option<usize> {
    segment.strip_prefix(prefix)?.parse().ok()
}

#[async_trait]
impl Drive for Supervisor {
    drive_basics!();
    fn kind(&self) -> TeamKind {
        TeamKind::Supervisor
    }
    fn members(&self) -> Vec<Member> {
        self.members.clone()
    }
    fn child(&self, segment: &str, _hint: &str) -> Option<Member> {
        if let (Some(n), Selector::Manager(m)) = (segment_number(segment, "select-"), &self.selector) {
            return (1..=self.max_turns).contains(&n).then(|| Member::Agent(m.clone()));
        }
        let (head, name) = segment.split_once(':')?;
        let n = segment_number(head, "turn-")?;
        (1..=self.max_turns).contains(&n).then(|| self.members.iter().find(|m| m.name() == name).cloned()).flatten()
    }
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome> {
        let task = prompt_text(prompt);
        let mut steps: Vec<TeamStep> = Vec::new();
        let mut transcript: Vec<(String, String)> = Vec::new();
        let mut last = Value::Null;
        let mut reason = format!("max_turns({})", self.max_turns);
        for turn in 1..=self.max_turns {
            let convo = if transcript.is_empty() {
                String::new()
            } else {
                let blocks: Vec<String> = transcript.iter().map(|(who, text)| format!("{who}: {}", text.replace('\n', "\n    "))).collect();
                format!("\n\nConversation so far:\n{}", blocks.join("\n"))
            };
            let choice = match &self.selector {
                Selector::Function(f) => f(&format!("{task}{convo}")),
                Selector::Manager(m) => {
                    let path = cx.path(&format!("select-{turn}"));
                    let q = cx.needs_prompt(&path).then(|| Input::Text(select_prompt(&format!("{task}{convo}"), &self.members, "Answer FINISH when the task is done.\n")));
                    let res = cx.run_member(&Member::Agent(m.clone()), &path, q).await?;
                    steps.push(TeamStep::new(path, m.name(), res.clone()));
                    if let Some(stop) = Outcome::stop_after(&steps, res.status) {
                        return Ok(stop(steps));
                    }
                    text_of(&output_of(&res))
                }
            };
            if choice.trim().eq_ignore_ascii_case("finish") {
                reason = "finish".into();
                break;
            }
            let member = pick(&choice, &self.members)?;
            let path = cx.path(&format!("turn-{turn}:{}", member.name()));
            let member_prompt = cx.needs_prompt(&path).then(|| Input::Messages(vec![Message::user(format!("{task}{convo}"))]));
            let res = cx.run_member(&member, &path, member_prompt).await?;
            steps.push(TeamStep::new(path, member.name(), res.clone()));
            if let Some(stop) = Outcome::stop_after(&steps, res.status) {
                return Ok(stop(steps));
            }
            last = output_of(&res);
            transcript.push((member.name(), text_of(&last)));
        }
        Ok(Outcome::completed(steps, last).with_reason(reason))
    }
}
team_api!(Supervisor);

// ------------------------------------------------------------------ parallel

/// Combines the results of a [`ParallelAgent`] (member name and result, in declaration order).
pub type CombineFn = Arc<dyn Fn(&[(String, RunResult)]) -> Value + Send + Sync>;

/// Every member runs at once on the same prompt (at most `max_concurrency` at a time).
///
/// `steps` keep declaration order. The output is `combine(results)` when given, else an object
/// `{member name: output}`. If one member fails the others are cancelled and that error is
/// returned. When one pauses, members still waiting for a slot do not start.
#[derive(Clone)]
pub struct ParallelAgent {
    name: String,
    description: String,
    agents: Vec<Member>,
    runner: Runner,
    runner_set: bool,
    combine: Option<CombineFn>,
    max_concurrency: usize,
}

impl ParallelAgent {
    /// A parallel team of at least one agent (unique names).
    pub fn new(name: impl Into<String>, agents: Vec<Agent>) -> Result<Self> {
        Self::with_members(name, agents)
    }
    /// A parallel team of at least one member, agents or nested teams (unique names).
    pub fn with_members<M: Into<Member>>(name: impl Into<String>, agents: impl IntoIterator<Item = M>) -> Result<Self> {
        let agents = members_of(agents);
        check_members(&agents)?;
        Ok(Self { name: name.into(), description: String::new(), agents, runner: Runner::new(), runner_set: false, combine: None, max_concurrency: 10 })
    }
    /// Shared runner (a nested team without its own uses its parent's).
    pub fn runner(mut self, r: Runner) -> Self {
        self.runner = r;
        self.runner_set = true;
        self
    }
    /// Description used when the team is exposed as a tool.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }
    /// Replace the default `{name: output}` object by `f(results)` (declaration order).
    pub fn combine(mut self, f: impl Fn(&[(String, RunResult)]) -> Value + Send + Sync + 'static) -> Self {
        self.combine = Some(Arc::new(f));
        self
    }
    /// At most `n` members run at the same time (default 10, at least 1).
    pub fn max_concurrency(mut self, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(NexuraError::Validation("max_concurrency must be an integer >= 1, got 0.".into()));
        }
        self.max_concurrency = n;
        Ok(self)
    }
}

#[async_trait]
impl Drive for ParallelAgent {
    drive_basics!();
    fn kind(&self) -> TeamKind {
        TeamKind::Parallel
    }
    fn members(&self) -> Vec<Member> {
        self.agents.clone()
    }
    fn child(&self, segment: &str, _hint: &str) -> Option<Member> {
        index_member(&self.agents, segment)
    }
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome> {
        let sem = Arc::new(tokio::sync::Semaphore::new(self.max_concurrency));
        let paused = AtomicBool::new(false);
        let work = self.agents.iter().enumerate().map(|(i, agent)| {
            let sem = sem.clone();
            let paused = &paused;
            async move {
                let path = cx.path(&i.to_string());
                let queued = sem.available_permits() == 0;
                let _permit = sem.acquire().await.map_err(|_| NexuraError::Other("the team's concurrency limit closed".into()))?;
                // members that had to wait for a slot do not start once another paused; members
                // being resumed always continue
                if queued && paused.load(Ordering::SeqCst) && cx.needs_prompt(&path) {
                    return Ok::<_, NexuraError>(None);
                }
                if cx.cancelled() && !cx.done.contains_key(&path) {
                    return Ok(None); // cancelled before this member started
                }
                let result = cx.run_member(agent, &path, Some(prompt.clone())).await?;
                if result.status == RunStatus::Paused {
                    paused.store(true, Ordering::SeqCst);
                }
                Ok(Some(TeamStep::new(path, agent.name(), result)))
            }
        });
        let steps: Vec<TeamStep> = futures::future::try_join_all(work).await?.into_iter().flatten().collect();
        if (steps.len() < self.agents.len() && cx.cancelled()) || steps.iter().any(|s| s.result.status == RunStatus::Cancelled) {
            return Ok(Outcome::cancelled(steps));
        }
        if steps.iter().any(|s| s.result.status == RunStatus::Paused) {
            return Ok(Outcome::paused(steps));
        }
        let by_name: Vec<(String, RunResult)> = steps.iter().map(|s| (s.member.clone(), s.result.clone())).collect();
        let output = match &self.combine {
            Some(f) => f(&by_name),
            None => Value::Object(by_name.iter().map(|(n, r)| (n.clone(), output_of(r))).collect()),
        };
        Ok(Outcome::completed(steps, output))
    }
}
team_api!(ParallelAgent);

// ------------------------------------------------------------------ loop

type UntilFn = Arc<dyn Fn(&RunResult) -> bool + Send + Sync>;

/// Run one member repeatedly, feeding each answer back, until `until` or the cap.
///
/// Iteration 1 gets the team's prompt; later iterations get `feedback(original prompt, last
/// result)`, by default the last output as text. The loop stops when `until(last result)` is true
/// or after `max_iterations` (1 to 100). Steps are named `iter-1`, `iter-2`, ... A resumed loop
/// keeps counting where it stopped and never asks `until` twice about an iteration.
#[derive(Clone)]
pub struct LoopAgent {
    name: String,
    description: String,
    agent: Member,
    runner: Runner,
    runner_set: bool,
    max_iterations: usize,
    until: Option<UntilFn>,
    feedback: Option<HandoffFn>,
}

impl LoopAgent {
    /// Loop `agent` at most `max_iterations` times (1 to 100).
    pub fn new(name: impl Into<String>, agent: Agent, max_iterations: usize) -> Result<Self> {
        Self::with_member(name, agent, max_iterations)
    }
    /// Loop an agent or a nested team at most `max_iterations` times (1 to 100).
    pub fn with_member(name: impl Into<String>, agent: impl Into<Member>, max_iterations: usize) -> Result<Self> {
        if !(1..=100).contains(&max_iterations) {
            return Err(NexuraError::Validation(format!("max_iterations must be an integer from 1 to 100, got {max_iterations}.")));
        }
        Ok(Self { name: name.into(), description: String::new(), agent: agent.into(), runner: Runner::new(), runner_set: false, max_iterations, until: None, feedback: None })
    }
    /// Shared runner (a nested loop without its own uses its parent's).
    pub fn runner(mut self, r: Runner) -> Self {
        self.runner = r;
        self.runner_set = true;
        self
    }
    /// Description used when the team is exposed as a tool.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }
    /// Stop as soon as `f(last result)` is true.
    pub fn until(mut self, f: impl Fn(&RunResult) -> bool + Send + Sync + 'static) -> Self {
        self.until = Some(Arc::new(f));
        self
    }
    /// The next iteration's prompt from `(original prompt text, last result)`.
    pub fn feedback(mut self, f: impl Fn(&str, &RunResult) -> String + Send + Sync + 'static) -> Self {
        self.feedback = Some(Arc::new(f));
        self
    }
}

#[async_trait]
impl Drive for LoopAgent {
    drive_basics!();
    fn kind(&self) -> TeamKind {
        TeamKind::Loop { max_iterations: self.max_iterations }
    }
    fn members(&self) -> Vec<Member> {
        vec![self.agent.clone()]
    }
    fn child(&self, segment: &str, _hint: &str) -> Option<Member> {
        let n = segment_number(segment, "iter-")?;
        (1..=self.max_iterations).contains(&n).then(|| self.agent.clone())
    }
    async fn drive(&self, prompt: &Input, cx: &Cx) -> Result<Outcome> {
        let mut steps: Vec<TeamStep> = Vec::new();
        let mut last: Option<RunResult> = None;
        for iteration in 1..=self.max_iterations {
            let path = cx.path(&format!("iter-{iteration}"));
            let member_prompt = cx.needs_prompt(&path).then(|| match (&last, &self.feedback) {
                (None, _) => prompt.clone(),
                (Some(l), Some(f)) => Input::Text(f(&prompt_text(prompt), l)),
                (Some(l), None) => Input::Text(text_of(&output_of(l))),
            });
            let finished_before = cx.done.contains_key(&path);
            let res = cx.run_member(&self.agent, &path, member_prompt).await?;
            steps.push(TeamStep::new(path, self.agent.name(), res.clone()));
            if let Some(stop) = Outcome::stop_after(&steps, res.status) {
                return Ok(stop(steps));
            }
            // an iteration finished before a pause already failed `until`: do not ask twice
            let stop_now = !finished_before && self.until.as_ref().is_some_and(|u| u(&res));
            last = Some(res);
            if stop_now {
                break;
            }
        }
        let out = last.map(|l| output_of(&l)).unwrap_or(Value::Null);
        Ok(Outcome::completed(steps, out))
    }
}
team_api!(LoopAgent);

/// JSON summary of a team result (names, paths, status), handy for logs.
pub fn summarize(r: &TeamResult) -> Value {
    json!({"team": r.name, "status": format!("{:?}", r.status), "steps": r.steps.iter().map(|s| json!({"path": s.path, "member": s.member})).collect::<Vec<_>>(), "stop_reason": r.stop_reason})
}
