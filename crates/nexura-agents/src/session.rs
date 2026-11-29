//! Sessions: versioned JSON serialization of transcripts and the [`SessionStore`] trait with
//! optimistic concurrency (compare-and-swap on a revision) and tombstones.
//!
//! Stores: [`InMemorySessionStore`] and [`JsonFileSessionStore`] (one JSON file per session,
//! atomic replace). The SQLite store lives in [`crate::session_sqlite`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Attachment, AttachmentSource, Message, NexuraError, Result, Role, ToolCall};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::history::is_retry_feedback;

/// Session payload schema version.
pub const SCHEMA_VERSION: i64 = 1;

/// A stored session.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSnapshot {
    /// Session id.
    pub session_id: String,
    /// Transcript.
    pub messages: Vec<Message>,
    /// Revision (0 = never saved; new sessions start at 1).
    pub revision: i64,
    /// `RunContext.state` at the end of the last run.
    pub state: Map<String, Value>,
}

fn attachment_to_value(a: &Attachment) -> Value {
    let mut m = Map::new();
    m.insert("mime_type".into(), a.mime_type.clone().into());
    match &a.source {
        AttachmentSource::Base64 { data } => m.insert("data".into(), data.clone().into()),
        AttachmentSource::Url { url } => m.insert("url".into(), url.clone().into()),
        AttachmentSource::FileId { file_id } => m.insert("file_id".into(), file_id.clone().into()),
    };
    if let Some(n) = &a.name {
        m.insert("name".into(), n.clone().into());
    }
    Value::Object(m)
}

fn attachment_from_value(v: &Value) -> Result<Attachment> {
    let mime = v.get("mime_type").and_then(Value::as_str).ok_or_else(|| NexuraError::Serialization("attachment without mime_type".into()))?;
    let source = if let Some(d) = v.get("data").and_then(Value::as_str) {
        AttachmentSource::Base64 { data: d.into() }
    } else if let Some(u) = v.get("url").and_then(Value::as_str) {
        AttachmentSource::Url { url: u.into() }
    } else if let Some(f) = v.get("file_id").and_then(Value::as_str) {
        AttachmentSource::FileId { file_id: f.into() }
    } else {
        return Err(NexuraError::Serialization("attachment needs data, url or file_id".into()));
    };
    Ok(Attachment { mime_type: mime.into(), source, name: v.get("name").and_then(Value::as_str).map(str::to_string) })
}

/// One message in the session JSON shape (`role, content, name, tool_call_id, tool_calls` always;
/// `attachments`/`provider_data`/`id`/`is_error` only when set).
pub fn message_to_value(m: &Message) -> Value {
    let mut o = Map::new();
    o.insert("role".into(), m.role.as_str().into());
    o.insert("content".into(), m.content.clone().map(Value::from).unwrap_or(Value::Null));
    o.insert("name".into(), m.name.clone().map(Value::from).unwrap_or(Value::Null));
    o.insert("tool_call_id".into(), m.tool_call_id.clone().map(Value::from).unwrap_or(Value::Null));
    if m.tool_calls.is_empty() {
        o.insert("tool_calls".into(), Value::Null);
    } else {
        let calls: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|tc| json!({"id": tc.id, "name": tc.name, "arguments": tc.arguments, "raw_arguments": tc.raw_arguments}))
            .collect();
        o.insert("tool_calls".into(), Value::Array(calls));
    }
    if !m.attachments.is_empty() {
        o.insert("attachments".into(), Value::Array(m.attachments.iter().map(attachment_to_value).collect()));
    }
    if let Some(p) = &m.provider_data {
        if !p.is_null() && p.as_object().is_none_or(|x| !x.is_empty()) {
            o.insert("provider_data".into(), p.clone());
        }
    }
    if let Some(id) = &m.id {
        o.insert("id".into(), id.clone().into());
    }
    if m.is_error {
        o.insert("is_error".into(), true.into());
    }
    Value::Object(o)
}

/// Inverse of [`message_to_value`].
pub fn message_from_value(raw: &Value) -> Result<Message> {
    let bad = |m: &str| NexuraError::Serialization(m.to_string());
    let role = match raw.get("role").and_then(Value::as_str) {
        Some("system") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        _ => return Err(bad("message has an invalid role")),
    };
    let mut tool_calls = Vec::new();
    if let Some(arr) = raw.get("tool_calls").and_then(Value::as_array) {
        for tc in arr {
            tool_calls.push(ToolCall {
                id: tc.get("id").and_then(Value::as_str).ok_or_else(|| bad("tool call without id"))?.to_string(),
                name: tc.get("name").and_then(Value::as_str).ok_or_else(|| bad("tool call without name"))?.to_string(),
                arguments: tc.get("arguments").cloned().unwrap_or_else(|| json!({})),
                raw_arguments: tc.get("raw_arguments").and_then(Value::as_str).map(str::to_string),
            });
        }
    }
    let mut attachments = Vec::new();
    if let Some(arr) = raw.get("attachments").and_then(Value::as_array) {
        for a in arr {
            attachments.push(attachment_from_value(a)?);
        }
    }
    let s = |k: &str| raw.get(k).and_then(Value::as_str).map(str::to_string);
    Ok(Message {
        role,
        content: s("content"),
        tool_calls,
        tool_call_id: s("tool_call_id"),
        name: s("name"),
        attachments,
        provider_data: raw.get("provider_data").filter(|v| v.is_object()).cloned(),
        id: s("id"),
        is_error: raw.get("is_error").and_then(Value::as_bool).unwrap_or(false),
    })
}

/// Serialize a transcript to the versioned session JSON (no pickle, UTF-8, non-ASCII unescaped).
pub fn serialize_session(session_id: &str, revision: i64, messages: &[Message], state: Option<&Map<String, Value>>) -> Result<String> {
    let mut payload = Map::new();
    payload.insert("schema_version".into(), SCHEMA_VERSION.into());
    payload.insert("session_id".into(), session_id.into());
    payload.insert("revision".into(), revision.into());
    payload.insert("messages".into(), Value::Array(messages.iter().map(message_to_value).collect()));
    if let Some(s) = state.filter(|s| !s.is_empty()) {
        payload.insert("state".into(), Value::Object(s.clone()));
    }
    serde_json::to_string(&Value::Object(payload)).map_err(|e| NexuraError::Serialization(format!("RunContext.state must be JSON-serialisable to be saved: {e}")))
}

/// Parse session JSON into `(session_id, revision, messages)`.
pub fn deserialize_session(data: &str) -> Result<(String, i64, Vec<Message>)> {
    let v: Value = serde_json::from_str(data).map_err(|e| NexuraError::Serialization(format!("Failed to decode session JSON: {e}")))?;
    let obj = v.as_object().ok_or_else(|| NexuraError::Serialization("Malformed session payload: expected JSON object.".into()))?;
    let version = obj.get("schema_version");
    if version.and_then(Value::as_i64) != Some(SCHEMA_VERSION) {
        let shown = version.map(crate::json_schema::py_repr).unwrap_or_else(|| "None".into());
        return Err(NexuraError::Serialization(format!("Unsupported session schema version: {shown} (expected {SCHEMA_VERSION}).")));
    }
    let (Some(id), Some(rev)) = (obj.get("session_id").and_then(Value::as_str), obj.get("revision").and_then(Value::as_i64)) else {
        return Err(NexuraError::Serialization("Missing or invalid session_id or revision in payload.".into()));
    };
    let mut messages = Vec::new();
    for m in obj.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
        messages.push(message_from_value(m)?);
    }
    Ok((id.to_string(), rev, messages))
}

/// The run state stored in a serialized session (empty when absent).
pub fn session_state(data: &str) -> Map<String, Value> {
    serde_json::from_str::<Value>(data).ok().and_then(|v| v.get("state").and_then(Value::as_object).cloned()).unwrap_or_default()
}

/// Persistence for conversation history with compare-and-swap writes.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Load a session.
    async fn get(&self, session_id: &str) -> Result<Option<SessionSnapshot>>;
    /// Save when `expected_revision` equals the stored revision (0 for a new session), else
    /// [`NexuraError::SessionConflict`]. The new revision is `old + 1` (continuing after a
    /// deleted session's tombstone).
    async fn save(&self, session_id: &str, messages: &[Message], expected_revision: i64, state: Option<&Map<String, Value>>) -> Result<SessionSnapshot>;
    /// Delete a session, leaving a tombstone with its last revision. Returns whether it existed.
    async fn delete(&self, session_id: &str) -> Result<bool>;
    /// All session ids, sorted.
    async fn list_sessions(&self) -> Result<Vec<String>>;
    /// Release resources.
    async fn close(&self) -> Result<()> {
        Ok(())
    }
}

/// Shared store handle.
pub type DynSessionStore = Arc<dyn SessionStore>;

#[derive(Default)]
struct MemInner {
    sessions: HashMap<String, SessionSnapshot>,
    tombstones: HashMap<String, i64>,
}

/// In-process store (deep-copied snapshots).
#[derive(Default, Clone)]
pub struct InMemorySessionStore {
    inner: Arc<Mutex<MemInner>>,
}

impl InMemorySessionStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl SessionStore for InMemorySessionStore {
    async fn get(&self, id: &str) -> Result<Option<SessionSnapshot>> {
        Ok(self.inner.lock().sessions.get(id).cloned())
    }
    async fn save(&self, id: &str, messages: &[Message], expected: i64, state: Option<&Map<String, Value>>) -> Result<SessionSnapshot> {
        // Serializing validates that state is JSON and round-trips like a persistent store.
        serialize_session(id, 0, messages, state)?;
        let mut g = self.inner.lock();
        let actual = g.sessions.get(id).map(|s| s.revision).unwrap_or(0);
        if actual != expected {
            return Err(NexuraError::SessionConflict { expected, actual });
        }
        let base = if actual == 0 { g.tombstones.remove(id).unwrap_or(0) } else { actual };
        let snap = SessionSnapshot { session_id: id.into(), messages: messages.to_vec(), revision: base + 1, state: state.cloned().unwrap_or_default() };
        g.sessions.insert(id.into(), snap.clone());
        Ok(snap)
    }
    async fn delete(&self, id: &str) -> Result<bool> {
        let mut g = self.inner.lock();
        match g.sessions.remove(id) {
            Some(s) => {
                g.tombstones.insert(id.into(), s.revision);
                Ok(true)
            }
            None => Ok(false),
        }
    }
    async fn list_sessions(&self) -> Result<Vec<String>> {
        let mut v: Vec<String> = self.inner.lock().sessions.keys().cloned().collect();
        v.sort();
        Ok(v)
    }
}

/// Durable store: one JSON file per session in a directory, replaced atomically
/// (write temp file, rename). Tombstones are `<id>.tomb` files. Session ids are hex-encoded in
/// file names, so no id can escape the directory.
#[derive(Clone)]
pub struct JsonFileSessionStore {
    dir: Arc<PathBuf>,
    lock: Arc<Mutex<()>>,
}

impl JsonFileSessionStore {
    /// Open (creating) the directory.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir: Arc::new(dir), lock: Arc::new(Mutex::new(())) })
    }

    fn path(&self, id: &str, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{ext}", hex::encode(id.as_bytes())))
    }

    fn read(&self, id: &str) -> Result<Option<SessionSnapshot>> {
        match std::fs::read_to_string(self.path(id, "json")) {
            Ok(s) => {
                let (sid, rev, messages) = deserialize_session(&s)?;
                Ok(Some(SessionSnapshot { session_id: sid, messages, revision: rev, state: session_state(&s) }))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn write_atomic(path: &std::path::Path, data: &str) -> Result<()> {
        let tmp = path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, data)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn run<T: Send + 'static>(&self, f: impl FnOnce(&Self) -> Result<T> + Send + 'static) -> impl std::future::Future<Output = Result<T>> {
        let this = self.clone();
        async move {
            tokio::task::spawn_blocking(move || {
                let lock = this.lock.clone();
                let _g = lock.lock();
                // The in-process mutex orders this instance's writers; the lock file orders
                // writers of other instances and processes using the same directory.
                let _dir = DirLock::acquire(&this.dir)?;
                f(&this)
            })
            .await
            .map_err(|e| NexuraError::Storage(e.to_string()))?
        }
    }
}

/// Cross-process mutual exclusion for a store directory: an exclusive-create lock file removed
/// on drop. A lock file older than 30 seconds is considered abandoned (crashed holder).
struct DirLock(PathBuf);

impl DirLock {
    fn acquire(dir: &std::path::Path) -> Result<Self> {
        let path = dir.join(".store.lock");
        let started = std::time::Instant::now();
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => return Ok(DirLock(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .is_some_and(|age| age > std::time::Duration::from_secs(30));
                    if stale {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    if started.elapsed() > std::time::Duration::from_secs(15) {
                        return Err(NexuraError::Storage("timed out waiting for the session store lock".into()));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[async_trait]
impl SessionStore for JsonFileSessionStore {
    async fn get(&self, id: &str) -> Result<Option<SessionSnapshot>> {
        let id = id.to_string();
        self.run(move |s| s.read(&id)).await
    }
    async fn save(&self, id: &str, messages: &[Message], expected: i64, state: Option<&Map<String, Value>>) -> Result<SessionSnapshot> {
        let (id, messages, state) = (id.to_string(), messages.to_vec(), state.cloned());
        self.run(move |s| {
            let actual = s.read(&id)?.map(|x| x.revision).unwrap_or(0);
            if actual != expected {
                return Err(NexuraError::SessionConflict { expected, actual });
            }
            let base = if actual == 0 {
                std::fs::read_to_string(s.path(&id, "tomb")).ok().and_then(|t| t.trim().parse::<i64>().ok()).unwrap_or(0)
            } else {
                actual
            };
            let rev = base + 1;
            let data = serialize_session(&id, rev, &messages, state.as_ref())?;
            Self::write_atomic(&s.path(&id, "json"), &data)?;
            let _ = std::fs::remove_file(s.path(&id, "tomb"));
            Ok(SessionSnapshot { session_id: id, messages, revision: rev, state: state.unwrap_or_default() })
        })
        .await
    }
    async fn delete(&self, id: &str) -> Result<bool> {
        let id = id.to_string();
        self.run(move |s| match s.read(&id)? {
            None => Ok(false),
            Some(snap) => {
                Self::write_atomic(&s.path(&id, "tomb"), &snap.revision.to_string())?;
                std::fs::remove_file(s.path(&id, "json"))?;
                Ok(true)
            }
        })
        .await
    }
    async fn list_sessions(&self) -> Result<Vec<String>> {
        self.run(|s| {
            let mut ids = Vec::new();
            for e in std::fs::read_dir(&*s.dir)? {
                let p = e?.path();
                if p.extension().and_then(|x| x.to_str()) == Some("json") {
                    if let Some(id) = p.file_stem().and_then(|x| x.to_str()).and_then(|h| hex::decode(h).ok()).and_then(|b| String::from_utf8(b).ok()) {
                        ids.push(id);
                    }
                }
            }
            ids.sort();
            Ok(ids)
        })
        .await
    }
}

/// Indices `i` such that `messages[..i]` leaves no tool call without its results.
pub fn fork_points(messages: &[Message]) -> Vec<usize> {
    let mut points = vec![0];
    let mut open: HashSet<&str> = HashSet::new();
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::Assistant => open.extend(m.tool_calls.iter().map(|t| t.id.as_str())),
            Role::Tool => {
                if let Some(id) = m.tool_call_id.as_deref() {
                    open.remove(id);
                }
            }
            _ => {}
        }
        if open.is_empty() {
            points.push(i + 1);
        }
    }
    points
}

/// Copy `source_id` (up to message index `at`, default all) to a new session. Never overwrites.
pub async fn fork_session(store: &dyn SessionStore, source_id: &str, new_id: &str, at: Option<usize>) -> Result<SessionSnapshot> {
    if source_id == new_id {
        return Err(NexuraError::Validation("fork_session needs a new session id different from the source.".into()));
    }
    let src = store.get(source_id).await?.ok_or_else(|| NexuraError::NotFound(format!("session '{source_id}'")))?;
    let at = at.unwrap_or(src.messages.len());
    if at > src.messages.len() || !fork_points(&src.messages).contains(&at) {
        return Err(NexuraError::Validation(format!("at={at} is not a fork point: a tool call would be separated from its results.")));
    }
    store.save(new_id, &src.messages[..at], 0, Some(&src.state)).await
}

/// Remove the last real user message (not retry feedback) and everything after it.
pub async fn pop_last_turn(store: &dyn SessionStore, session_id: &str) -> Result<Option<SessionSnapshot>> {
    let Some(snap) = store.get(session_id).await? else { return Ok(None) };
    let Some(idx) = snap.messages.iter().rposition(|m| m.role == Role::User && !is_retry_feedback(m)) else { return Ok(None) };
    store.save(session_id, &snap.messages[..idx], snap.revision, Some(&snap.state)).await.map(Some)
}

/// Sessions grouped by id with their message counts (convenience for admin UIs and tests).
pub async fn session_sizes(store: &dyn SessionStore) -> Result<BTreeMap<String, usize>> {
    let mut out = BTreeMap::new();
    for id in store.list_sessions().await? {
        if let Some(s) = store.get(&id).await? {
            out.insert(id, s.messages.len());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs() -> Vec<Message> {
        vec![
            Message::system("sys"),
            Message::user("नमस्ते"),
            Message::assistant_tool_calls(None, vec![ToolCall::new("c1", "f", json!({"a": "é"}))]),
            Message::tool(&nexura_core::ToolResult { tool_call_id: "c1".into(), name: "f".into(), content: "r".into(), is_error: true }),
            Message::assistant("done"),
        ]
    }

    #[test]
    fn roundtrip_unicode_and_shape() {
        let m = msgs();
        let s = serialize_session("s", 3, &m, Some(json!({"k": 1}).as_object().unwrap())).unwrap();
        assert!(s.contains("नमस्ते") && s.contains("\"schema_version\":1"));
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["messages"][0]["tool_calls"], Value::Null);
        assert_eq!(v["messages"][2]["tool_calls"][0]["raw_arguments"], Value::Null);
        let (id, rev, back) = deserialize_session(&s).unwrap();
        assert_eq!((id.as_str(), rev), ("s", 3));
        assert_eq!(back, m);
        assert_eq!(session_state(&s)["k"], 1);
        assert!(deserialize_session(r#"{"schema_version":2,"session_id":"s","revision":1}"#).unwrap_err().to_string().contains("Unsupported session schema version: 2"));
    }

    async fn cas_and_tombstones(store: &dyn SessionStore) {
        let a = store.save("a", &msgs(), 0, None).await.unwrap();
        assert_eq!(a.revision, 1);
        let e = store.save("a", &msgs(), 0, None).await.unwrap_err();
        assert!(matches!(e, NexuraError::SessionConflict { expected: 0, actual: 1 }));
        let b = store.save("a", &msgs()[..2], 1, Some(json!({"x": [1]}).as_object().unwrap())).await.unwrap();
        assert_eq!(b.revision, 2);
        assert_eq!(store.get("a").await.unwrap().unwrap().state["x"], json!([1]));
        assert!(store.delete("a").await.unwrap());
        assert!(!store.delete("a").await.unwrap());
        assert!(store.get("a").await.unwrap().is_none());
        let c = store.save("a", &msgs(), 0, None).await.unwrap();
        assert_eq!(c.revision, 3, "recreated session continues the revision count");
        assert!(matches!(store.save("zz", &msgs(), 5, None).await.unwrap_err(), NexuraError::SessionConflict { expected: 5, actual: 0 }));
        assert_eq!(store.list_sessions().await.unwrap(), vec!["a".to_string()]);
    }

    #[tokio::test]
    async fn memory_store_cas() {
        cas_and_tombstones(&InMemorySessionStore::new()).await;
    }

    #[tokio::test]
    async fn file_store_cas_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let s1 = JsonFileSessionStore::open(dir.path()).unwrap();
        cas_and_tombstones(&s1).await;
        // A second instance on the same directory sees the data and conflicts on stale revisions.
        let s2 = JsonFileSessionStore::open(dir.path()).unwrap();
        let snap = s2.get("a").await.unwrap().unwrap();
        assert_eq!(snap.revision, 3);
        assert!(s2.save("a", &snap.messages, 1, None).await.is_err());
        assert!(s2.save("../evil", &snap.messages, 0, None).await.is_ok());
        assert!(dir.path().read_dir().unwrap().all(|e| e.unwrap().path().parent() == Some(dir.path())));
    }

    #[tokio::test]
    async fn file_store_compare_and_swap_holds_across_instances() {
        let dir = tempfile::tempdir().unwrap();
        let mut tasks = Vec::new();
        for i in 0..8 {
            let path = dir.path().to_path_buf();
            tasks.push(tokio::spawn(async move {
                // each task has its own instance, like separate processes would
                let store = JsonFileSessionStore::open(path).unwrap();
                store.save("race", &[Message::user(format!("writer {i}"))], 0, None).await
            }));
        }
        let mut ok = 0;
        let mut conflicts = 0;
        for t in tasks {
            match t.await.unwrap() {
                Ok(_) => ok += 1,
                Err(NexuraError::SessionConflict { .. }) => conflicts += 1,
                Err(e) => panic!("unexpected {e}"),
            }
        }
        assert_eq!((ok, conflicts), (1, 7), "exactly one writer wins the revision");
        assert!(!dir.path().join(".store.lock").exists());
    }

    #[tokio::test]
    async fn fork_and_pop() {
        let store = InMemorySessionStore::new();
        store.save("s", &msgs(), 0, None).await.unwrap();
        assert!(fork_session(&store, "s", "s", None).await.is_err());
        assert!(fork_session(&store, "s", "f", Some(3)).await.is_err(), "splits the tool call from its result");
        let f = fork_session(&store, "s", "f", Some(2)).await.unwrap();
        assert_eq!(f.messages.len(), 2);
        assert!(fork_session(&store, "s", "f", None).await.is_err(), "never overwrites");
        let p = pop_last_turn(&store, "s").await.unwrap().unwrap();
        assert_eq!(p.messages.len(), 1);
    }
}
