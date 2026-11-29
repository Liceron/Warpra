//! Versioned prompt registry: prompts managed outside code and plugged into agents.
//!
//! Templates use `{{ name }}` and dotted `{{ user.name }}` lookups into JSON objects only: no
//! attribute access, calls, filters or expressions. Substitution is a single pass (braces inside
//! a value are never interpreted again), extra variables are ignored, and `\{{` / `\}}` write
//! literal braces. JSON string values are inserted verbatim; other JSON values use their JSON
//! text (`true`, `42`, `null`, `[1,2]`).
//!
//! Every [`PromptVersion`] carries `name`, `version`, labels, metadata, a creation timestamp and
//! the SHA-256 of its template (verified on load). [`PromptRegistry::register`] returns the newest
//! version when the template is unchanged; `latest` always moves to the newest version and a
//! label points at one version per prompt. [`FilePromptStore`] keeps one JSON file per prompt
//! (atomic temp file + rename, process lock plus an OS `flock`); [`InMemoryPromptStore`] is for
//! tests.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nexura_agents::RunContext;
use parking_lot::Mutex;
use regex::Regex;
use serde_json::{json, Value};

use crate::error::{Result, ToolsError};

const MAX_TEMPLATE_CHARS: usize = 200_000;

fn check_name<'a>(value: &'a str, what: &str) -> Result<&'a str> {
    let ok = !value.is_empty()
        && value.chars().count() <= 100
        && value.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && !value.starts_with('.')
        && !value.contains("..");
    if !ok {
        return Err(ToolsError::Invalid(format!("invalid prompt {what} '{value}': use 1-100 characters from A-Za-z0-9_.- and do not start with '.' or contain '..'")));
    }
    Ok(value)
}

fn segment_re() -> &'static Regex {
    static R: once_cell::sync::Lazy<Regex> = once_cell::sync::Lazy::new(|| Regex::new(r"^[A-Za-z_][A-Za-z0-9_]*$").unwrap());
    &R
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Part {
    Lit(String),
    Var(Vec<String>),
}

fn scan_tags(template: &str) -> Result<Vec<Part>> {
    if template.chars().count() > MAX_TEMPLATE_CHARS {
        return Err(ToolsError::PromptSyntax(format!("prompt template exceeds {MAX_TEMPLATE_CHARS} characters")));
    }
    let bytes = template.as_bytes();
    let n = template.len();
    let mut parts = Vec::new();
    let mut buf = String::new();
    let mut pos = 0;
    let mut opener: Option<Option<usize>> = None;
    let mut closer: Option<Option<usize>> = None;
    while pos < n {
        if opener.is_none_or(|o| o.is_some_and(|p| p < pos)) {
            opener = Some(template[pos..].find("{{").map(|p| p + pos));
        }
        if closer.is_none_or(|c| c.is_some_and(|p| p < pos)) {
            closer = Some(template[pos..].find("}}").map(|p| p + pos));
        }
        let (o, c) = (opener.flatten(), closer.flatten());
        if o.is_none() && c.is_none() {
            break;
        }
        let is_open = c.is_none() || o.is_some_and(|o| o < c.expect("some"));
        let at = if is_open { o.expect("some") } else { c.expect("some") };
        let token = if is_open { "{{" } else { "}}" };
        if at > pos && bytes[at - 1] == b'\\' {
            buf.push_str(&template[pos..at - 1]);
            buf.push_str(token);
            pos = at + 2;
            continue;
        }
        if !is_open {
            return Err(ToolsError::PromptSyntax(format!("unbalanced '}}}}' near offset {at}; write '\\}}}}' for a literal")));
        }
        let Some(end) = template[at + 2..].find("}}").map(|p| p + at + 2) else {
            return Err(ToolsError::PromptSyntax(format!("unclosed '{{{{' near offset {at}; write '\\{{{{' for a literal")));
        };
        let raw = &template[at + 2..end];
        let expr = raw.trim();
        let segments: Vec<&str> = expr.split('.').collect();
        if expr.is_empty() || !segments.iter().all(|s| segment_re().is_match(s)) {
            let shown: String = raw.chars().take(80).collect();
            return Err(ToolsError::PromptSyntax(format!("invalid tag '{{{{{shown}}}}}': only {{{{ name }}}} or {{{{ name.key }}}} are allowed (no calls, filters or expressions)")));
        }
        if segments.iter().any(|s| s.starts_with("__")) {
            return Err(ToolsError::PromptSyntax(format!("invalid tag '{expr}': names may not start with '__'")));
        }
        buf.push_str(&template[pos..at]);
        if !buf.is_empty() {
            parts.push(Part::Lit(std::mem::take(&mut buf)));
        }
        parts.push(Part::Var(segments.into_iter().map(str::to_string).collect()));
        pos = end + 2;
    }
    buf.push_str(&template[pos..]);
    if !buf.is_empty() {
        parts.push(Part::Lit(buf));
    }
    Ok(parts)
}

fn sha(template: &str) -> String {
    nexura_core::canonical::sha256_hex(template.as_bytes())
}

/// One immutable version of a named prompt template.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptVersion {
    /// Prompt name.
    pub name: String,
    /// Version number (>= 1).
    pub version: u32,
    /// Template text.
    pub template: String,
    /// Labels pointing at this version.
    pub labels: Vec<String>,
    /// Free-form JSON metadata.
    pub metadata: Value,
    /// RFC 3339 creation time.
    pub created_at: String,
    /// SHA-256 hex of the template.
    pub sha256: String,
}

impl PromptVersion {
    /// Validate and build. An empty `created_at` becomes now; a recorded `sha256` must match.
    pub fn new(name: &str, version: u32, template: &str, labels: Vec<String>, metadata: Value, created_at: &str, sha256: &str) -> Result<Self> {
        check_name(name, "name")?;
        if version < 1 {
            return Err(ToolsError::Invalid("prompt version must be >= 1".into()));
        }
        scan_tags(template)?;
        let digest = sha(template);
        if !sha256.is_empty() && sha256 != digest {
            return Err(ToolsError::Prompt(format!("prompt '{name}' v{version} does not match its recorded sha256")));
        }
        Ok(Self {
            name: name.to_string(),
            version,
            template: template.to_string(),
            labels,
            metadata: if metadata.is_null() { json!({}) } else { metadata },
            created_at: if created_at.is_empty() { chrono::Utc::now().to_rfc3339() } else { created_at.to_string() },
            sha256: digest,
        })
    }

    /// Required variable paths (dotted), in order of first use.
    pub fn variables(&self) -> Vec<String> {
        let mut seen: Vec<String> = Vec::new();
        for p in scan_tags(&self.template).unwrap_or_default() {
            if let Part::Var(segs) = p {
                let path = segs.join(".");
                if !seen.contains(&path) {
                    seen.push(path);
                }
            }
        }
        seen
    }

    /// Substitute `variables` (a JSON object) in one pass; extra variables are ignored.
    pub fn render(&self, variables: &Value) -> Result<String> {
        let mut out = String::new();
        let mut missing: Vec<String> = Vec::new();
        for part in scan_tags(&self.template)? {
            match part {
                Part::Lit(s) => out.push_str(&s),
                Part::Var(segs) => {
                    let mut cur = Some(variables);
                    for s in &segs {
                        cur = cur.and_then(|v| v.as_object()).and_then(|m| m.get(s));
                    }
                    match cur {
                        Some(Value::String(s)) => out.push_str(s),
                        Some(v) => out.push_str(&v.to_string()),
                        None => {
                            let path = segs.join(".");
                            if !missing.contains(&path) {
                                missing.push(path);
                            }
                        }
                    }
                }
            }
        }
        if !missing.is_empty() {
            return Err(ToolsError::PromptVariables {
                message: format!("prompt '{}' v{} is missing variables: {}. Dotted names only look up object keys.", self.name, self.version, missing.join(", ")),
                missing,
            });
        }
        Ok(out)
    }

    /// JSON form (the on-disk record).
    pub fn to_value(&self) -> Value {
        json!({"name": self.name, "version": self.version, "template": self.template, "labels": self.labels, "metadata": self.metadata, "created_at": self.created_at, "sha256": self.sha256})
    }

    /// Rebuild from [`to_value`](Self::to_value); verifies the recorded digest.
    pub fn from_value(v: &Value) -> Result<Self> {
        let field = |k: &str| v.get(k).ok_or_else(|| ToolsError::Prompt(format!("prompt record is missing field '{k}'")));
        let s = |k: &str| field(k).and_then(|x| x.as_str().map(str::to_string).ok_or_else(|| ToolsError::Prompt(format!("prompt field '{k}' must be a string"))));
        let version = field("version")?.as_u64().filter(|n| *n >= 1 && *n <= u32::MAX as u64).ok_or_else(|| ToolsError::Prompt("prompt field 'version' must be a positive integer".into()))? as u32;
        let labels = match v.get("labels") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| ToolsError::Prompt("prompt labels must be strings".into()))).collect::<Result<_>>()?,
            Some(_) => return Err(ToolsError::Prompt("prompt labels must be a list".into())),
        };
        Self::new(&s("name")?, version, &s("template")?, labels, v.get("metadata").cloned().unwrap_or(Value::Null), v.get("created_at").and_then(Value::as_str).unwrap_or(""), v.get("sha256").and_then(Value::as_str).unwrap_or(""))
    }
}

/// Persistence for prompt versions. `update` is an atomic read-modify-write on one name.
pub trait PromptStore: Send + Sync {
    /// Sorted prompt names.
    fn names(&self) -> Result<Vec<String>>;
    /// All versions of `name`, oldest first (empty if unknown).
    fn load(&self, name: &str) -> Result<Vec<PromptVersion>>;
    /// Load the versions of `name` under the store lock, call `f`, and save what it returns
    /// (`None` leaves the store unchanged).
    fn update(&self, name: &str, f: &mut dyn FnMut(Vec<PromptVersion>) -> Result<Option<Vec<PromptVersion>>>) -> Result<()>;
}

/// Process-local store, for tests and prototypes.
#[derive(Default)]
pub struct InMemoryPromptStore {
    data: Mutex<BTreeMap<String, Vec<PromptVersion>>>,
}

impl InMemoryPromptStore {
    /// Empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

impl PromptStore for InMemoryPromptStore {
    fn names(&self) -> Result<Vec<String>> {
        Ok(self.data.lock().keys().cloned().collect())
    }
    fn load(&self, name: &str) -> Result<Vec<PromptVersion>> {
        Ok(self.data.lock().get(name).cloned().unwrap_or_default())
    }
    fn update(&self, name: &str, f: &mut dyn FnMut(Vec<PromptVersion>) -> Result<Option<Vec<PromptVersion>>>) -> Result<()> {
        let mut g = self.data.lock();
        if let Some(new) = f(g.get(name).cloned().unwrap_or_default())? {
            g.insert(name.to_string(), new);
        }
        Ok(())
    }
}

fn dir_locks() -> &'static Mutex<HashMap<PathBuf, Arc<Mutex<()>>>> {
    static L: once_cell::sync::Lazy<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));
    &L
}

/// One JSON file per prompt name (`<dir>/<name>.json`) holding all versions.
pub struct FilePromptStore {
    dir: PathBuf,
    lock: Arc<Mutex<()>>,
}

fn io_err(e: impl std::fmt::Display) -> ToolsError {
    ToolsError::Prompt(format!("io error: {e}"))
}

impl FilePromptStore {
    /// Store in `dir` (created on first write). Stores on the same directory in this process
    /// share one lock; an OS file lock (`.prompts.lock`, Unix) serialises other processes.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref().to_path_buf();
        let key = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        let lock = dir_locks().lock().entry(key).or_default().clone();
        Self { dir, lock }
    }

    fn path(&self, name: &str) -> Result<PathBuf> {
        Ok(self.dir.join(format!("{}.json", check_name(name, "name")?)))
    }

    fn read(&self, name: &str) -> Result<Vec<PromptVersion>> {
        let path = self.path(name)?;
        let raw = match std::fs::read_to_string(&path) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(io_err(e)),
        };
        let corrupt = |e: &dyn std::fmt::Display| ToolsError::Prompt(format!("prompt file {name}.json is corrupt: {e}"));
        let data: Value = serde_json::from_str(&raw).map_err(|e| corrupt(&e))?;
        let items = data.get("versions").and_then(Value::as_array).ok_or_else(|| corrupt(&"missing 'versions'"))?;
        let mut versions = items.iter().map(PromptVersion::from_value).collect::<Result<Vec<_>>>().map_err(|e| corrupt(&e))?;
        versions.sort_by_key(|v| v.version);
        Ok(versions)
    }

    fn write(&self, name: &str, versions: &[PromptVersion]) -> Result<()> {
        use std::io::Write;
        let path = self.path(name)?;
        std::fs::create_dir_all(&self.dir).map_err(io_err)?;
        let payload = serde_json::to_string_pretty(&json!({"name": name, "versions": versions.iter().map(PromptVersion::to_value).collect::<Vec<_>>()})).map_err(io_err)?;
        let tmp = self.dir.join(format!(".{name}.{:016x}.tmp", rand::random::<u64>()));
        let result = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(payload.as_bytes())?;
            f.sync_all()?;
            std::fs::rename(&tmp, &path)
        })();
        if let Err(e) = result {
            let _ = std::fs::remove_file(&tmp);
            return Err(io_err(e));
        }
        Ok(())
    }

    /// OS advisory lock held until the returned file is dropped.
    fn os_lock(&self) -> Result<Option<std::fs::File>> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            std::fs::create_dir_all(&self.dir).map_err(io_err)?;
            let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(self.dir.join(".prompts.lock")).map_err(io_err)?;
            // SAFETY: flock on a valid, owned file descriptor; the lock is released when `f` drops.
            let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                return Err(io_err(std::io::Error::last_os_error()));
            }
            Ok(Some(f))
        }
        #[cfg(not(unix))]
        {
            Ok(None)
        }
    }
}

impl PromptStore for FilePromptStore {
    fn names(&self) -> Result<Vec<String>> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return Ok(Vec::new()) };
        let mut found: Vec<String> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let p = e.path();
                let stem = p.file_stem()?.to_str()?.to_string();
                (p.extension()?.to_str()? == "json" && check_name(&stem, "name").is_ok()).then_some(stem)
            })
            .collect();
        found.sort();
        Ok(found)
    }
    fn load(&self, name: &str) -> Result<Vec<PromptVersion>> {
        self.read(name)
    }
    fn update(&self, name: &str, f: &mut dyn FnMut(Vec<PromptVersion>) -> Result<Option<Vec<PromptVersion>>>) -> Result<()> {
        self.path(name)?;
        let _process = self.lock.lock();
        let _os = self.os_lock()?;
        if let Some(new) = f(self.read(name)?)? {
            self.write(name, &new)?;
        }
        Ok(())
    }
}

/// Register, version, label and resolve prompts.
#[derive(Clone)]
pub struct PromptRegistry {
    store: Arc<dyn PromptStore>,
}

impl Default for PromptRegistry {
    fn default() -> Self {
        Self::new(Arc::new(InMemoryPromptStore::new()))
    }
}

impl PromptRegistry {
    /// Registry over `store`.
    pub fn new(store: Arc<dyn PromptStore>) -> Self {
        Self { store }
    }

    /// Add a new version. The same template as the newest version returns that version (labels
    /// and metadata are then ignored). `latest` always moves to the new version; other `labels`
    /// move to it too (a label points at one version per prompt).
    pub fn register(&self, name: &str, template: &str, labels: &[&str], metadata: Value) -> Result<PromptVersion> {
        check_name(name, "name")?;
        scan_tags(template)?;
        let mut wanted: Vec<String> = Vec::new();
        for l in labels.iter().copied().chain(["latest"]) {
            check_name(l, "label")?;
            if !wanted.iter().any(|w| w == l) {
                wanted.push(l.to_string());
            }
        }
        let mut result: Option<PromptVersion> = None;
        self.store.update(name, &mut |existing| {
            if let Some(last) = existing.last() {
                if last.template == template {
                    result = Some(last.clone());
                    return Ok(None);
                }
            }
            let number = existing.last().map_or(1, |l| l.version + 1);
            let mut all: Vec<PromptVersion> = existing
                .into_iter()
                .map(|mut v| {
                    v.labels.retain(|x| !wanted.contains(x));
                    v
                })
                .collect();
            let created = PromptVersion::new(name, number, template, wanted.clone(), metadata.clone(), "", "")?;
            all.push(created.clone());
            result = Some(created);
            Ok(Some(all))
        })?;
        result.ok_or_else(|| ToolsError::Prompt("prompt store did not run the update".into()))
    }

    /// All versions, oldest first; unknown names are an error.
    pub fn versions(&self, name: &str) -> Result<Vec<PromptVersion>> {
        let found = self.store.load(check_name(name, "name")?)?;
        if found.is_empty() {
            return Err(ToolsError::PromptNotFound(format!("unknown prompt '{name}'")));
        }
        Ok(found)
    }

    /// Prompt names.
    pub fn names(&self) -> Result<Vec<String>> {
        self.store.names()
    }

    /// Fetch by `version` or `label` (default `latest`); passing both is an error.
    pub fn get(&self, name: &str, version: Option<u32>, label: Option<&str>) -> Result<PromptVersion> {
        if version.is_some() && label.is_some() {
            return Err(ToolsError::Invalid("pass version or label, not both".into()));
        }
        let found = self.versions(name)?;
        if let Some(v) = version {
            return found.into_iter().find(|x| x.version == v).ok_or_else(|| ToolsError::PromptNotFound(format!("prompt '{name}' has no version {v}")));
        }
        let wanted = label.unwrap_or("latest");
        found.into_iter().find(|x| x.labels.iter().any(|l| l == wanted)).ok_or_else(|| ToolsError::PromptNotFound(format!("prompt '{name}' has no label '{wanted}'")))
    }

    /// Point `label` (for example `production`) at `version`; other versions lose it.
    pub fn set_label(&self, name: &str, label: &str, version: u32) -> Result<PromptVersion> {
        check_name(label, "label")?;
        check_name(name, "name")?;
        let mut result: Option<PromptVersion> = None;
        self.store.update(name, &mut |found| {
            if found.is_empty() {
                return Err(ToolsError::PromptNotFound(format!("unknown prompt '{name}'")));
            }
            if !found.iter().any(|v| v.version == version) {
                return Err(ToolsError::PromptNotFound(format!("prompt '{name}' has no version {version}")));
            }
            let updated: Vec<PromptVersion> = found
                .into_iter()
                .map(|mut v| {
                    v.labels.retain(|x| x != label);
                    if v.version == version {
                        v.labels.push(label.to_string());
                    }
                    v
                })
                .collect();
            result = updated.iter().find(|v| v.version == version).cloned();
            Ok(Some(updated))
        })?;
        result.ok_or_else(|| ToolsError::Prompt("prompt store did not run the update".into()))
    }

    /// Start building an instructions provider for `name`.
    pub fn instructions(&self, name: &str) -> PromptInstructions {
        PromptInstructions { registry: self.clone(), name: name.to_string(), label: None, version: None, variables: Variables::None, pin: false }
    }
}

enum Variables {
    None,
    Static(Value),
    Dynamic(Arc<dyn Fn(&RunContext) -> Value + Send + Sync>),
}

/// The prompt that produced a rendering (recorded on the run context).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRef {
    /// Prompt name.
    pub name: String,
    /// Version used.
    pub version: u32,
    /// Template digest.
    pub sha256: String,
}

/// Resolves and renders a prompt on every run, so moving a label such as `production` takes
/// effect on the next run of an existing agent.
pub struct PromptInstructions {
    registry: PromptRegistry,
    name: String,
    label: Option<String>,
    version: Option<u32>,
    variables: Variables,
    pin: bool,
}

/// Run-context metadata key under which the resolved prompt is recorded.
pub const PROMPT_METADATA_KEY: &str = "nexura.prompt";

impl PromptInstructions {
    /// Resolve this label on every run (default `production`). Ignored with a `version`.
    pub fn label(mut self, label: &str) -> Self {
        self.label = Some(label.to_string());
        self
    }
    /// Use a fixed version.
    pub fn version(mut self, version: u32) -> Self {
        self.version = Some(version);
        self
    }
    /// Static variables (a JSON object).
    pub fn variables(mut self, vars: Value) -> Self {
        self.variables = Variables::Static(vars);
        self
    }
    /// Variables computed from the run context on every run.
    pub fn variables_fn(mut self, f: impl Fn(&RunContext) -> Value + Send + Sync + 'static) -> Self {
        self.variables = Variables::Dynamic(Arc::new(f));
        self
    }
    /// Resolve once now instead of on every run.
    pub fn pin(mut self, pin: bool) -> Self {
        self.pin = pin;
        self
    }

    fn resolve(&self) -> Result<PromptVersion> {
        if self.version.is_some() && self.label.is_some() {
            return Err(ToolsError::Invalid("pass version or label, not both".into()));
        }
        let label = if self.version.is_some() { None } else { Some(self.label.as_deref().unwrap_or("production")) };
        self.registry.get(&self.name, self.version, label)
    }

    /// Validate eagerly (and, with `pin`, resolve once). Call before handing the provider to an
    /// agent so a missing prompt fails at build time rather than at run time.
    pub fn build(mut self) -> Result<Self> {
        let first = self.resolve()?;
        if self.pin {
            self.version = Some(first.version);
            self.label = None;
        }
        Ok(self)
    }

    /// Render for `ctx` and return the text plus the prompt reference.
    pub fn render(&self, ctx: &RunContext) -> Result<(String, PromptRef)> {
        let prompt = self.resolve()?;
        let vars = match &self.variables {
            Variables::None => json!({}),
            Variables::Static(v) => v.clone(),
            Variables::Dynamic(f) => f(ctx),
        };
        let text = prompt.render(&vars)?;
        Ok((text, PromptRef { name: prompt.name, version: prompt.version, sha256: prompt.sha256 }))
    }

    /// The closure for `AgentBuilder::instructions_fn`: renders the prompt and records
    /// `{name, version, sha256}` under [`PROMPT_METADATA_KEY`] in the run metadata. A resolution
    /// or rendering failure returns `[nexura prompt error: <message>]` as the instructions (the
    /// closure cannot fail); call [`render`](Self::render) for a fallible path.
    pub fn into_fn(self) -> impl Fn(&RunContext) -> String + Send + Sync + 'static {
        move |ctx| match self.render(ctx) {
            Ok((text, r)) => {
                ctx.metadata_set(PROMPT_METADATA_KEY, json!({"name": r.name, "version": r.version, "sha256": r.sha256}));
                text
            }
            Err(e) => format!("[nexura prompt error: {e}]"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> PromptRegistry {
        PromptRegistry::default()
    }

    fn pv(t: &str) -> PromptVersion {
        PromptVersion::new("p", 1, t, vec![], Value::Null, "", "").unwrap()
    }

    #[test]
    fn rendering_rules() {
        let p = pv("Hello {{ user.name }}, welcome to {{product}}! {{ user.name }} again.");
        assert_eq!(p.variables(), ["user.name", "product"]);
        assert_eq!(p.render(&json!({"user": {"name": "Ada"}, "product": "Nexura", "extra": 1})).unwrap(), "Hello Ada, welcome to Nexura! Ada again.");
        // single pass: braces inside values stay literal
        assert_eq!(pv("{{ a }}").render(&json!({"a": "{{ b }}", "b": "NO"})).unwrap(), "{{ b }}");
        // non-string values use JSON text
        assert_eq!(pv("{{a}}|{{b}}|{{c}}|{{d}}").render(&json!({"a": 42, "b": true, "c": null, "d": [1, "x"]})).unwrap(), "42|true|null|[1,\"x\"]");
        // missing variables are collected once each, in order
        match pv("{{ b }} {{ a.x }} {{ b }}").render(&json!({"a": {"y": 1}})) {
            Err(ToolsError::PromptVariables { missing, message }) => {
                assert_eq!(missing, ["b", "a.x"]);
                assert!(message.contains("missing variables: b, a.x"));
            }
            other => panic!("{other:?}"),
        }
        // dotted lookup does not index into strings or arrays
        assert!(PromptVersion::new("p", 1, "{{ a.0 }}", vec![], Value::Null, "", "").is_err(), "no index lookups");
        assert!(pv("{{ a.b }}").render(&json!({"a": ["x"]})).is_err());
        assert!(pv("{{ a.b }}").render(&json!({"a": "str"})).is_err());
        assert!(pv("{{ a }}").render(&Value::Null).is_err());
        // literals, escapes and unicode
        assert_eq!(pv("héllo \\{{ not a tag \\}} {{ x }}").render(&json!({"x": "é"})).unwrap(), "héllo {{ not a tag }} é");
        assert_eq!(pv("no tags at all").render(&json!({})).unwrap(), "no tags at all");
        assert_eq!(pv("").render(&json!({})).unwrap(), "");
    }

    #[test]
    fn syntax_errors() {
        for bad in ["{{ unclosed", "stray }} close", "{{ }}", "{{ a b }}", "{{ a.b. }}", "{{ 1a }}", "{{ f(x) }}", "{{ a|upper }}", "{{ __class__ }}", "{{ a.__dict__ }}", "{{ a-b }}", "{{{ a }}}"] {
            let r = PromptVersion::new("p", 1, bad, vec![], Value::Null, "", "");
            assert!(matches!(r, Err(ToolsError::PromptSyntax(_))), "{bad:?} -> {r:?}");
        }
        assert!(PromptVersion::new("p", 1, &"x".repeat(MAX_TEMPLATE_CHARS + 1), vec![], Value::Null, "", "").is_err());
        assert!(PromptVersion::new("p", 1, &"x".repeat(MAX_TEMPLATE_CHARS), vec![], Value::Null, "", "").is_ok());
        // many escapes stay linear
        assert!(PromptVersion::new("p", 1, &"\\{{".repeat(60_000), vec![], Value::Null, "", "").is_ok());
    }

    #[test]
    fn names_are_validated() {
        for bad in ["", ".hidden", "a/b", "a..b", "sp ace", &"a".repeat(101)] {
            assert!(PromptVersion::new(bad, 1, "x", vec![], Value::Null, "", "").is_err(), "{bad:?}");
            assert!(reg().register(bad, "x", &[], Value::Null).is_err());
        }
        assert!(reg().register("ok.name-1_x", "x", &[], Value::Null).is_ok());
        assert!(reg().register("n", "x", &["bad label"], Value::Null).is_err());
        assert!(PromptVersion::new("p", 0, "x", vec![], Value::Null, "", "").is_err());
    }

    #[test]
    fn versioning_labels_and_digest() {
        let r = reg();
        let v1 = r.register("support", "You help {{ user.name }}.", &[], json!({"author": "me"})).unwrap();
        assert_eq!((v1.version, v1.labels.clone()), (1, vec!["latest".to_string()]));
        assert_eq!(v1.sha256, nexura_core::canonical::sha256_hex(b"You help {{ user.name }}."));
        assert_eq!(v1.metadata, json!({"author": "me"}));
        assert!(chrono::DateTime::parse_from_rfc3339(&v1.created_at).is_ok());
        // same template: same version, nothing changes
        let again = r.register("support", "You help {{ user.name }}.", &["production"], Value::Null).unwrap();
        assert_eq!(again, v1);
        assert!(r.get("support", None, Some("production")).is_err());
        let v2 = r.register("support", "You assist {{ user.name }}.", &["staging"], Value::Null).unwrap();
        assert_eq!(v2.version, 2);
        assert_eq!(v2.labels, ["staging", "latest"]);
        assert_eq!(r.get("support", None, None).unwrap().version, 2);
        assert_eq!(r.get("support", Some(1), None).unwrap().template, "You help {{ user.name }}.");
        assert!(r.get("support", Some(1), Some("latest")).unwrap_err().to_string().contains("not both"));
        assert!(matches!(r.get("support", Some(9), None), Err(ToolsError::PromptNotFound(_))));
        assert!(matches!(r.get("nope", None, None), Err(ToolsError::PromptNotFound(_))));
        assert!(matches!(r.get("support", None, Some("zzz")), Err(ToolsError::PromptNotFound(_))));
        // labels move
        r.set_label("support", "production", 1).unwrap();
        assert_eq!(r.get("support", None, Some("production")).unwrap().version, 1);
        r.set_label("support", "production", 2).unwrap();
        assert_eq!(r.get("support", None, Some("production")).unwrap().version, 2);
        assert!(!r.versions("support").unwrap()[0].labels.contains(&"production".to_string()));
        assert!(r.set_label("support", "production", 7).is_err());
        assert!(r.set_label("nope", "production", 1).is_err());
        // a third version steals `latest`; registering the old text again is a new version
        let v3 = r.register("support", "You help {{ user.name }}.", &[], Value::Null).unwrap();
        assert_eq!(v3.version, 3);
        assert_eq!(r.versions("support").unwrap().iter().filter(|v| v.labels.contains(&"latest".to_string())).count(), 1);
        assert_eq!(r.names().unwrap(), ["support"]);
        // a recorded digest must match
        assert!(PromptVersion::new("p", 1, "x", vec![], Value::Null, "", "deadbeef").is_err());
    }

    #[test]
    fn file_store_round_trip_atomicity_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("prompts");
        let r = PromptRegistry::new(Arc::new(FilePromptStore::new(&root)));
        assert!(r.names().unwrap().is_empty());
        r.register("support", "v1 {{ a }}", &["production"], json!({"k": 1})).unwrap();
        r.register("support", "v2 {{ a }}", &[], Value::Null).unwrap();
        r.register("other.prompt", "x", &[], Value::Null).unwrap();
        // a second registry on the same directory sees everything
        let r2 = PromptRegistry::new(Arc::new(FilePromptStore::new(&root)));
        assert_eq!(r2.names().unwrap(), ["other.prompt", "support"]);
        let vs = r2.versions("support").unwrap();
        assert_eq!(vs.len(), 2);
        assert_eq!(vs[0].labels, ["production"]);
        assert_eq!(vs[0].metadata, json!({"k": 1}));
        assert_eq!(r2.get("support", None, Some("production")).unwrap().render(&json!({"a": "!"})).unwrap(), "v1 !");
        let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(root.join("support.json")).unwrap()).unwrap();
        assert_eq!(on_disk["name"], "support");
        assert_eq!(on_disk["versions"][1]["sha256"], nexura_core::canonical::sha256_hex(b"v2 {{ a }}"));
        let leftovers: Vec<_> = std::fs::read_dir(&root).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".tmp")).collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        // tampering with the template is detected through the digest
        let tampered = std::fs::read_to_string(root.join("support.json")).unwrap().replace("v2 {{ a }}", "v2 EVIL");
        std::fs::write(root.join("support.json"), tampered).unwrap();
        assert!(r2.versions("support").unwrap_err().to_string().contains("corrupt"));
        std::fs::write(root.join("support.json"), "{not json").unwrap();
        assert!(matches!(r2.get("support", None, None), Err(ToolsError::Prompt(_))));
        // stray files are ignored in names()
        std::fs::write(root.join("README.md"), "x").unwrap();
        std::fs::write(root.join(".hidden.json"), "{}").unwrap();
        assert_eq!(r2.names().unwrap(), ["other.prompt", "support"]);
    }

    #[test]
    fn concurrent_registration_is_serialised() {
        let dir = tempfile::tempdir().unwrap();
        let r = PromptRegistry::new(Arc::new(FilePromptStore::new(dir.path())));
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let r = r.clone();
                std::thread::spawn(move || r.register("p", &format!("template {i}"), &[], Value::Null).unwrap().version)
            })
            .collect();
        let mut versions: Vec<u32> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        versions.sort();
        assert_eq!(versions, (1..=8).collect::<Vec<_>>());
        assert_eq!(r.versions("p").unwrap().len(), 8);
    }

    #[test]
    fn instructions_resolve_per_run_and_record_prompt() {
        let r = reg();
        r.register("support", "Help {{ user.name }} with {{ product }}.", &["production"], Value::Null).unwrap();
        let ctx = RunContext::new("run-1", "Support");
        let ins = r.instructions("support").variables(json!({"user": {"name": "Ada"}, "product": "Nexura"})).build().unwrap();
        let (text, pref) = ins.render(&ctx).unwrap();
        assert_eq!(text, "Help Ada with Nexura.");
        assert_eq!((pref.name.as_str(), pref.version), ("support", 1));
        // promotion applies to the next run of an existing provider
        r.register("support", "Assist {{ user.name }}.", &[], Value::Null).unwrap();
        r.set_label("support", "production", 2).unwrap();
        let f = ins.into_fn();
        assert_eq!(f(&ctx), "Assist Ada.");
        let meta = ctx.metadata_get(PROMPT_METADATA_KEY).unwrap();
        assert_eq!(meta["version"], 2);
        assert_eq!(meta["sha256"], nexura_core::canonical::sha256_hex(b"Assist {{ user.name }}."));
        // pin resolves once
        let pinned = r.instructions("support").variables(json!({"user": {"name": "Bo"}})).pin(true).build().unwrap();
        r.register("support", "Third {{ user.name }}.", &["production"], Value::Null).unwrap();
        assert_eq!(pinned.into_fn()(&ctx), "Assist Bo.");
        // dynamic variables
        let dynamic = r.instructions("support").label("latest").variables_fn(|c| json!({"user": {"name": c.agent_name.clone()}})).build().unwrap();
        assert_eq!(dynamic.into_fn()(&ctx), "Third Support.");
        // errors: build fails eagerly, the closure reports in-band
        assert!(r.instructions("nope").build().is_err());
        assert!(r.instructions("support").version(1).label("x").build().is_err());
        let broken = r.instructions("support").label("latest").build().unwrap();
        assert!(broken.into_fn()(&ctx).starts_with("[nexura prompt error: "));
    }
}
