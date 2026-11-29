//! Root-jailed workspace tools: `fs_list`, `fs_read`, `fs_search` (pure) and `fs_write`,
//! `fs_edit` (non-idempotent, optionally approval-gated).
//!
//! [`ScopedFilesystem`] is either in memory or a directory on disk (Unix). Paths are relative,
//! at most 1024 chars and 16 components, with no empty, `.` or `..` components and no `\`, `:`,
//! NUL or control characters (so absolute paths and traversal are refused before any I/O).
//! On disk:
//!
//! * every directory component is checked with `lstat` and refused when it is a symlink;
//! * files are opened with `O_NOFOLLOW`, must be regular and singly linked (no hard-link
//!   aliasing of outside files);
//! * the whole workspace is inventoried against caps (`max_file_bytes`, `max_total_bytes`,
//!   `max_entries`); a workspace containing symlinks, hard links or special files is refused by
//!   `list`, `write` and `search`;
//! * writes go to an exclusive temp file (`.nexura-<hex>`, mode 0600) in the target directory,
//!   are fsynced and renamed over the target; the parent directory identity (dev, inode) is
//!   re-verified before the rename.
//!
//! Known gap versus the Python port: there is no Landlock layer and operations are path based
//! (not `openat`-relative), so a *local attacker who can rename directories inside the root
//! while an operation runs* can still win a race between the final check and the syscall. Use
//! a root that only the agent process can modify.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::error::{Result, ToolsError};

fn fs_err(msg: impl Into<String>) -> ToolsError {
    ToolsError::Fs(msg.into())
}

/// Size limits of a workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsLimits {
    /// Largest file in bytes.
    pub max_file_bytes: usize,
    /// Sum of all file sizes in bytes.
    pub max_total_bytes: usize,
    /// Files plus directories.
    pub max_entries: usize,
}

impl Default for FsLimits {
    fn default() -> Self {
        Self { max_file_bytes: 64 * 1024, max_total_bytes: 1024 * 1024, max_entries: 256 }
    }
}

/// Validate a workspace path and split it into components.
pub fn validate_path(path: &str) -> Result<Vec<&str>> {
    if path.is_empty() || path.chars().count() > 1024 {
        return Err(fs_err("workspace path must be a non-empty relative path of at most 1024 characters"));
    }
    let parts: Vec<&str> = path.split('/').collect();
    if parts.iter().any(|p| p.is_empty() || *p == "." || *p == "..") || path.chars().any(|c| c == '\\' || c == ':' || c.is_control()) {
        return Err(fs_err("workspace paths cannot be absolute or contain '.', '..', empty components, '\\', ':' or control characters"));
    }
    if parts.len() > 16 {
        return Err(fs_err("workspace paths may have at most 16 components"));
    }
    if parts.iter().any(|p| p.starts_with(".nexura-")) {
        return Err(fs_err("names starting with '.nexura-' are reserved"));
    }
    Ok(parts)
}

/// One `fs_search` hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    /// Workspace path.
    pub path: String,
    /// 1-based line number.
    pub line: usize,
    /// The matching line (cut to 200 characters).
    pub text: String,
}

enum Backend {
    Memory(Mutex<BTreeMap<String, String>>),
    Disk { root: PathBuf },
}

struct Inner {
    backend: Backend,
    limits: FsLimits,
    scope_id: String,
    /// Serialises every operation (cap checks are read-modify-write).
    lock: Mutex<()>,
}

/// A bounded workspace shared by cloning.
#[derive(Clone)]
pub struct ScopedFilesystem {
    inner: Arc<Inner>,
}

fn random_hex() -> String {
    format!("{:016x}{:016x}", rand::random::<u64>(), rand::random::<u64>())
}

impl ScopedFilesystem {
    /// In-memory workspace.
    pub fn memory(limits: FsLimits) -> Result<Self> {
        Self::check_limits(&limits)?;
        Ok(Self { inner: Arc::new(Inner { backend: Backend::Memory(Mutex::new(BTreeMap::new())), limits, scope_id: format!("memory:{}", random_hex()), lock: Mutex::new(()) }) })
    }

    /// Workspace rooted at an existing directory (Unix only). The root path itself is
    /// canonicalised once (the operator controls it); everything below it is walked without
    /// following links.
    #[cfg(unix)]
    pub fn open(root: impl AsRef<Path>, limits: FsLimits) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        Self::check_limits(&limits)?;
        let root = std::fs::canonicalize(root.as_ref()).map_err(|e| fs_err(format!("cannot open workspace root: {e}")))?;
        let md = std::fs::metadata(&root).map_err(|e| fs_err(format!("cannot open workspace root: {e}")))?;
        if !md.is_dir() {
            return Err(fs_err("workspace root is not a directory"));
        }
        let scope_id = format!("directory:{}:{}:{}", root.display(), md.dev(), md.ino());
        Ok(Self { inner: Arc::new(Inner { backend: Backend::Disk { root }, limits, scope_id, lock: Mutex::new(()) }) })
    }

    /// Directory workspaces need Unix no-follow semantics.
    #[cfg(not(unix))]
    pub fn open(_root: impl AsRef<Path>, _limits: FsLimits) -> Result<Self> {
        Err(fs_err("directory workspaces require a Unix platform; use ScopedFilesystem::memory"))
    }

    fn check_limits(l: &FsLimits) -> Result<()> {
        if l.max_file_bytes == 0 || l.max_total_bytes == 0 || l.max_entries == 0 {
            return Err(ToolsError::Invalid("filesystem caps must be positive".into()));
        }
        Ok(())
    }

    /// Stable identity used as the approval scope (directory identity or a unique memory id).
    pub fn scope_id(&self) -> &str {
        &self.inner.scope_id
    }

    /// The configured limits.
    pub fn limits(&self) -> FsLimits {
        self.inner.limits
    }

    /// All file paths, sorted.
    pub fn list(&self) -> Result<Vec<String>> {
        let _g = self.inner.lock.lock();
        let (sizes, entries) = self.inventory()?;
        self.check_caps(&sizes, &entries)?;
        Ok(sizes.into_keys().collect())
    }

    /// Read one UTF-8 file.
    pub fn read(&self, path: &str) -> Result<String> {
        let _g = self.inner.lock.lock();
        self.read_unlocked(path)
    }

    /// Replace (or create) a file, creating parent directories within the caps.
    pub fn write(&self, path: &str, content: &str) -> Result<String> {
        let _g = self.inner.lock.lock();
        self.write_unlocked(path, content)
    }

    /// Replace exactly one literal match of `old` with `new`.
    pub fn edit(&self, path: &str, old: &str, new: &str) -> Result<String> {
        let _g = self.inner.lock.lock();
        let content = self.read_unlocked(path)?;
        if old.is_empty() || content.matches(old).count() != 1 {
            return Err(fs_err("edit requires exactly one non-empty literal match"));
        }
        self.write_unlocked(path, &content.replacen(old, new, 1))
    }

    /// Literal substring search, optionally below `prefix` (a file or directory path).
    pub fn search(&self, query: &str, prefix: Option<&str>, max_results: usize, case_sensitive: bool) -> Result<Vec<SearchHit>> {
        if query.is_empty() {
            return Err(fs_err("search query must not be empty"));
        }
        if let Some(p) = prefix {
            validate_path(p)?;
        }
        let _g = self.inner.lock.lock();
        let (sizes, entries) = self.inventory()?;
        self.check_caps(&sizes, &entries)?;
        let needle = if case_sensitive { query.to_string() } else { query.to_lowercase() };
        let mut hits = Vec::new();
        for path in sizes.keys() {
            if let Some(p) = prefix {
                if path != p && !path.starts_with(&format!("{p}/")) {
                    continue;
                }
            }
            let Ok(content) = self.read_unlocked(path) else { continue }; // binary / vanished files are skipped
            for (i, line) in content.lines().enumerate() {
                let hay = if case_sensitive { line.to_string() } else { line.to_lowercase() };
                if hay.contains(&needle) {
                    hits.push(SearchHit { path: path.clone(), line: i + 1, text: line.chars().take(200).collect() });
                    if hits.len() >= max_results {
                        return Ok(hits);
                    }
                }
            }
        }
        Ok(hits)
    }

    fn check_caps(&self, sizes: &BTreeMap<String, usize>, entries: &BTreeSet<String>) -> Result<()> {
        let l = &self.inner.limits;
        if entries.len() > l.max_entries {
            return Err(fs_err("workspace entry cap exceeded"));
        }
        if sizes.values().sum::<usize>() > l.max_total_bytes {
            return Err(fs_err("workspace total size cap exceeded"));
        }
        if sizes.values().any(|s| *s > l.max_file_bytes) {
            return Err(fs_err("workspace file size cap exceeded"));
        }
        Ok(())
    }

    fn inventory(&self) -> Result<(BTreeMap<String, usize>, BTreeSet<String>)> {
        match &self.inner.backend {
            Backend::Memory(m) => {
                let files = m.lock();
                let sizes = files.iter().map(|(p, t)| (p.clone(), t.len())).collect();
                let mut entries = BTreeSet::new();
                for p in files.keys() {
                    let parts: Vec<&str> = p.split('/').collect();
                    for i in 1..=parts.len() {
                        entries.insert(parts[..i].join("/"));
                    }
                }
                Ok((sizes, entries))
            }
            #[cfg(unix)]
            Backend::Disk { root } => disk::scan(root, &self.inner.limits),
            #[cfg(not(unix))]
            Backend::Disk { .. } => Err(fs_err("unsupported platform")),
        }
    }

    fn read_unlocked(&self, path: &str) -> Result<String> {
        let parts = validate_path(path)?;
        match &self.inner.backend {
            Backend::Memory(m) => m.lock().get(path).cloned().ok_or_else(|| fs_err(format!("no such file: {path}"))),
            #[cfg(unix)]
            Backend::Disk { root } => disk::read(root, &parts, self.inner.limits.max_file_bytes),
            #[cfg(not(unix))]
            Backend::Disk { .. } => {
                let _ = parts;
                Err(fs_err("unsupported platform"))
            }
        }
    }

    fn write_unlocked(&self, path: &str, content: &str) -> Result<String> {
        let parts = validate_path(path)?;
        let (mut sizes, mut entries) = self.inventory()?;
        for i in 1..parts.len() {
            if sizes.contains_key(&parts[..i].join("/")) {
                return Err(fs_err("a file cannot be used as a directory"));
            }
        }
        if entries.contains(path) && !sizes.contains_key(path) {
            return Err(fs_err("a directory cannot be replaced by a file"));
        }
        if content.len() > self.inner.limits.max_file_bytes {
            return Err(fs_err(format!("file exceeds the {} byte limit", self.inner.limits.max_file_bytes)));
        }
        sizes.insert(path.to_string(), content.len());
        for i in 1..=parts.len() {
            entries.insert(parts[..i].join("/"));
        }
        self.check_caps(&sizes, &entries)?;
        match &self.inner.backend {
            Backend::Memory(m) => {
                m.lock().insert(path.to_string(), content.to_string());
            }
            #[cfg(unix)]
            Backend::Disk { root } => disk::write(root, &parts, content.as_bytes())?,
            #[cfg(not(unix))]
            Backend::Disk { .. } => return Err(fs_err("unsupported platform")),
        }
        Ok(path.to_string())
    }

    /// The five workspace tools.
    pub fn tools(&self, require_write_approval: bool) -> Vec<Arc<dyn Tool>> {
        [FsOp::Read, FsOp::List, FsOp::Search, FsOp::Write, FsOp::Edit]
            .into_iter()
            .map(|op| Arc::new(FsTool { fs: self.clone(), op, approval: require_write_approval && op.is_write() }) as Arc<dyn Tool>)
            .collect()
    }
}

#[cfg(unix)]
mod disk {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Write};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};

    use super::{fs_err, random_hex, FsLimits};
    use crate::error::Result;

    type Ident = (u64, u64);

    fn ident(md: &fs::Metadata) -> Ident {
        (md.dev(), md.ino())
    }

    /// Walk the directory components of `parts[..n-1]` below `root` without following links.
    fn walk_parent(root: &Path, parts: &[&str], create: bool) -> Result<(PathBuf, Ident)> {
        let mut cur = root.to_path_buf();
        for part in &parts[..parts.len() - 1] {
            let next = cur.join(part);
            match fs::symlink_metadata(&next) {
                Ok(md) if md.file_type().is_symlink() => return Err(fs_err("the workspace refuses symlinks")),
                Ok(md) if md.is_dir() => {}
                Ok(_) => return Err(fs_err("a path component is not a directory")),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => {
                    if let Err(e) = fs::create_dir(&next) {
                        if e.kind() != std::io::ErrorKind::AlreadyExists {
                            return Err(fs_err(format!("cannot create directory: {e}")));
                        }
                    }
                    let md = fs::symlink_metadata(&next).map_err(|e| fs_err(e.to_string()))?;
                    if !md.is_dir() || md.file_type().is_symlink() {
                        return Err(fs_err("the workspace refuses symlinks"));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(fs_err("no such file or directory")),
                Err(e) => return Err(fs_err(e.to_string())),
            }
            cur = next;
        }
        let md = fs::symlink_metadata(&cur).map_err(|e| fs_err(e.to_string()))?;
        Ok((cur, ident(&md)))
    }

    fn check_parent(root: &Path, parts: &[&str], expected: Ident) -> Result<()> {
        let (_, now) = walk_parent(root, parts, false)?;
        if now != expected {
            return Err(fs_err("workspace parent moved or changed during the operation"));
        }
        Ok(())
    }

    pub(super) fn read(root: &Path, parts: &[&str], max: usize) -> Result<String> {
        let (parent, id) = walk_parent(root, parts, false)?;
        let target = parent.join(parts[parts.len() - 1]);
        let md = fs::symlink_metadata(&target).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => fs_err("no such file"),
            _ => fs_err(e.to_string()),
        })?;
        if md.file_type().is_symlink() {
            return Err(fs_err("the workspace refuses symlinks"));
        }
        if !md.is_file() {
            return Err(fs_err("workspace reads require regular files"));
        }
        let file = OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(&target).map_err(|_| fs_err("cannot open file (symlinks are refused)"))?;
        let opened = file.metadata().map_err(|e| fs_err(e.to_string()))?;
        if !opened.is_file() || opened.nlink() != 1 || ident(&opened) != ident(&md) {
            return Err(fs_err("workspace reads require regular, singly linked files"));
        }
        let mut data = Vec::new();
        file.take(max as u64 + 1).read_to_end(&mut data).map_err(|e| fs_err(e.to_string()))?;
        check_parent(root, parts, id)?;
        if data.len() > max {
            return Err(fs_err("workspace file size cap exceeded"));
        }
        String::from_utf8(data).map_err(|_| fs_err("file is not valid UTF-8"))
    }

    pub(super) fn write(root: &Path, parts: &[&str], data: &[u8]) -> Result<()> {
        let (parent, id) = walk_parent(root, parts, true)?;
        let name = parts[parts.len() - 1];
        let target = parent.join(name);
        if let Ok(md) = fs::symlink_metadata(&target) {
            if md.file_type().is_symlink() || !md.is_file() {
                return Err(fs_err("refusing to replace a symlink or non-regular file"));
            }
        }
        let temp = parent.join(format!(".nexura-{}", random_hex()));
        let result = (|| -> Result<()> {
            let mut f = OpenOptions::new().write(true).create_new(true).mode(0o600).custom_flags(libc::O_NOFOLLOW).open(&temp).map_err(|e| fs_err(format!("cannot create temp file: {e}")))?;
            f.write_all(data).map_err(|e| fs_err(e.to_string()))?;
            f.sync_all().map_err(|e| fs_err(e.to_string()))?;
            check_parent(root, parts, id)?;
            fs::rename(&temp, &target).map_err(|e| fs_err(format!("cannot replace file: {e}")))?;
            if let Ok(d) = fs::File::open(&parent) {
                let _ = d.sync_all();
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    pub(super) fn scan(root: &Path, limits: &FsLimits) -> Result<(BTreeMap<String, usize>, BTreeSet<String>)> {
        let mut sizes = BTreeMap::new();
        let mut entries = BTreeSet::new();
        fn walk(dir: &Path, prefix: &str, depth: usize, limits: &FsLimits, sizes: &mut BTreeMap<String, usize>, entries: &mut BTreeSet<String>) -> Result<()> {
            if depth > 16 {
                return Err(fs_err("workspace directory depth exceeded"));
            }
            for entry in fs::read_dir(dir).map_err(|e| fs_err(e.to_string()))? {
                let entry = entry.map_err(|e| fs_err(e.to_string()))?;
                let name = entry.file_name().to_string_lossy().into_owned();
                let path = format!("{prefix}{name}");
                entries.insert(path.clone());
                if entries.len() > limits.max_entries {
                    return Err(fs_err("workspace entry cap exceeded"));
                }
                let md = fs::symlink_metadata(entry.path()).map_err(|e| fs_err(e.to_string()))?;
                if md.is_dir() {
                    walk(&entry.path(), &format!("{path}/"), depth + 1, limits, sizes, entries)?;
                } else if md.is_file() && md.nlink() == 1 {
                    sizes.insert(path, md.len() as usize);
                } else {
                    return Err(fs_err("the workspace refuses symlinks, hard links and special files"));
                }
            }
            Ok(())
        }
        walk(root, "", 0, limits, &mut sizes, &mut entries)?;
        Ok((sizes, entries))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FsOp {
    Read,
    List,
    Search,
    Write,
    Edit,
}

impl FsOp {
    fn is_write(self) -> bool {
        matches!(self, FsOp::Write | FsOp::Edit)
    }
    fn name(self) -> &'static str {
        match self {
            FsOp::Read => "fs_read",
            FsOp::List => "fs_list",
            FsOp::Search => "fs_search",
            FsOp::Write => "fs_write",
            FsOp::Edit => "fs_edit",
        }
    }
}

struct FsTool {
    fs: ScopedFilesystem,
    op: FsOp,
    approval: bool,
}

#[async_trait]
impl Tool for FsTool {
    fn spec(&self) -> ToolSpec {
        let (desc, params) = match self.op {
            FsOp::Read => ("Read a UTF-8 file in the scoped workspace.", json!({"type":"object","properties":{"path":{"type":"string","description":"Relative file path."}},"required":["path"]})),
            FsOp::List => ("List files in the scoped workspace.", json!({"type":"object","properties":{}})),
            FsOp::Search => (
                "Search the workspace files for a literal text and return matching lines as path:line: text.",
                json!({"type":"object","properties":{
                    "query":{"type":"string","description":"Literal text to find."},
                    "path":{"type":"string","description":"Optional file or directory to search below."},
                    "case_sensitive":{"type":"boolean","description":"Default true."},
                    "max_results":{"type":"integer","minimum":1,"maximum":200,"description":"Default 50."}
                },"required":["query"]}),
            ),
            FsOp::Write => (
                "Replace a workspace file with UTF-8 text.",
                json!({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}),
            ),
            FsOp::Edit => (
                "Replace exactly one literal match in a workspace file.",
                json!({"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}),
            ),
        };
        ToolSpec::new(self.op.name(), desc, params)
    }
    fn effect(&self) -> ToolEffect {
        if self.op.is_write() {
            ToolEffect::NonIdempotent
        } else {
            ToolEffect::Pure
        }
    }
    fn requires_approval(&self) -> bool {
        self.approval
    }
    fn tags(&self) -> Vec<String> {
        vec!["origin:harness:filesystem".into(), format!("approval_scope:{}", self.fs.scope_id())]
    }
    async fn call(&self, arguments: Value, _ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let s = |k: &str| arguments.get(k).and_then(Value::as_str).map(str::to_string);
        let need = |k: &str| s(k).ok_or_else(|| nexura_core::NexuraError::ToolValidation { tool: self.op.name().into(), message: format!("'{k}' must be a string") });
        let fs = self.fs.clone();
        let op = self.op;
        let (path, content, old, new, query, prefix) = (
            if matches!(op, FsOp::Read | FsOp::Write | FsOp::Edit) { need("path")? } else { String::new() },
            if op == FsOp::Write { need("content")? } else { String::new() },
            if op == FsOp::Edit { need("old")? } else { String::new() },
            if op == FsOp::Edit { need("new")? } else { String::new() },
            if op == FsOp::Search { need("query")? } else { String::new() },
            s("path"),
        );
        let case_sensitive = arguments.get("case_sensitive").and_then(Value::as_bool).unwrap_or(true);
        let max_results = arguments.get("max_results").and_then(Value::as_u64).map_or(50, |n| (n as usize).clamp(1, 200));
        let result = tokio::task::spawn_blocking(move || -> Result<String> {
            match op {
                FsOp::Read => fs.read(&path),
                FsOp::List => Ok(serde_json::to_string(&fs.list()?).unwrap_or_default()),
                FsOp::Search => {
                    let hits = fs.search(&query, prefix.as_deref(), max_results, case_sensitive)?;
                    Ok(if hits.is_empty() { "No matches.".to_string() } else { hits.iter().map(|h| format!("{}:{}: {}", h.path, h.line, h.text)).collect::<Vec<_>>().join("\n") })
                }
                FsOp::Write => fs.write(&path, &content),
                FsOp::Edit => fs.edit(&path, &old, &new),
            }
        })
        .await
        .map_err(|e| nexura_core::NexuraError::ToolExecution { tool: op.name().into(), message: e.to_string() })?;
        Ok(match result {
            Ok(text) if self.op == FsOp::List => ToolOutput::json(serde_json::from_str(&text).unwrap_or(Value::String(text))),
            Ok(text) => ToolOutput::text(text),
            Err(e) => ToolOutput::error(e.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> FsLimits {
        FsLimits { max_file_bytes: 64, max_total_bytes: 200, max_entries: 8 }
    }

    fn both() -> Vec<(&'static str, ScopedFilesystem, Option<tempfile::TempDir>)> {
        let dir = tempfile::tempdir().unwrap();
        vec![("memory", ScopedFilesystem::memory(small()).unwrap(), None), ("disk", ScopedFilesystem::open(dir.path(), small()).unwrap(), Some(dir))]
    }

    #[test]
    fn path_validation() {
        for bad in ["", "/etc/passwd", "../x", "a/../b", "a//b", "./a", "a/.", "a\\b", "c:x", "a\0b", "a\nb", ".nexura-1", "d/.nexura-x", &"a/".repeat(17), &"x".repeat(1025)] {
            assert!(validate_path(bad).is_err(), "{bad:?}");
        }
        assert_eq!(validate_path("a/b/c.txt").unwrap(), ["a", "b", "c.txt"]);
        assert!(validate_path("a/".repeat(15).trim_end_matches('/')).is_ok());
        assert!(validate_path(".hidden").is_ok());
    }

    #[test]
    fn crud_edit_and_caps_on_both_backends() {
        for (name, fs, _keep) in both() {
            fs.write("notes/a.txt", "hello world\nsecond line").unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(fs.read("notes/a.txt").unwrap(), "hello world\nsecond line", "{name}");
            assert_eq!(fs.list().unwrap(), ["notes/a.txt"], "{name}");
            fs.write("notes/a.txt", "replaced").unwrap();
            assert_eq!(fs.read("notes/a.txt").unwrap(), "replaced");
            assert!(fs.read("missing.txt").is_err(), "{name}");
            // edit: exactly one match
            fs.write("e.txt", "a b a").unwrap();
            assert!(fs.edit("e.txt", "a", "x").is_err(), "{name}: ambiguous");
            assert!(fs.edit("e.txt", "zzz", "x").is_err(), "{name}: no match");
            assert!(fs.edit("e.txt", "", "x").is_err(), "{name}: empty");
            fs.edit("e.txt", "b", "B").unwrap();
            assert_eq!(fs.read("e.txt").unwrap(), "a B a");
            // dir/file confusion
            assert!(fs.write("notes", "x").is_err(), "{name}: dir replaced by file");
            assert!(fs.write("e.txt/inner", "x").is_err(), "{name}: file used as dir");
            // caps
            assert!(fs.write("big.txt", &"x".repeat(65)).is_err(), "{name}: file cap");
            for i in 0..3 {
                let _ = fs.write(&format!("f{i}.txt"), &"y".repeat(60));
            }
            assert!(fs.write("g.txt", &"z".repeat(60)).is_err(), "{name}: total cap");
            let mut tiny = ScopedFilesystem::memory(FsLimits { max_entries: 2, ..small() }).unwrap();
            tiny.write("a", "1").unwrap();
            tiny.write("b", "1").unwrap();
            assert!(tiny.write("c", "1").is_err());
            tiny = ScopedFilesystem::memory(small()).unwrap();
            tiny.write("d/e/f", "1").unwrap();
            assert_eq!(tiny.list().unwrap(), ["d/e/f"]);
        }
    }

    #[test]
    fn search_works() {
        for (name, fs, _keep) in both() {
            fs.write("a/one.txt", "Alpha\nbeta GAMMA\n").unwrap();
            fs.write("b/two.txt", "gamma\n").unwrap();
            let hits = fs.search("gamma", None, 10, true).unwrap();
            assert_eq!(hits, vec![SearchHit { path: "b/two.txt".into(), line: 1, text: "gamma".into() }], "{name}");
            assert_eq!(fs.search("gamma", None, 10, false).unwrap().len(), 2);
            assert_eq!(fs.search("gamma", Some("a"), 10, false).unwrap().len(), 1);
            assert_eq!(fs.search("gamma", Some("a/one.txt"), 10, false).unwrap().len(), 1);
            assert_eq!(fs.search("gamma", None, 1, false).unwrap().len(), 1);
            assert!(fs.search("", None, 5, true).is_err());
            assert!(fs.search("x", Some("../etc"), 5, true).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escapes_are_refused() {
        use std::os::unix::fs::symlink;
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "TOP SECRET").unwrap();
        let root = tempfile::tempdir().unwrap();
        let fs = ScopedFilesystem::open(root.path(), FsLimits::default()).unwrap();
        fs.write("ok/file.txt", "fine").unwrap();
        // a symlinked directory pointing outside
        symlink(outside.path(), root.path().join("escape")).unwrap();
        // a symlinked file pointing outside
        symlink(outside.path().join("secret.txt"), root.path().join("ok/link.txt")).unwrap();
        // a symlink to /etc/passwd
        symlink("/etc/passwd", root.path().join("passwd")).unwrap();
        assert!(fs.read("escape/secret.txt").is_err());
        assert!(fs.read("ok/link.txt").is_err());
        assert!(fs.read("passwd").is_err());
        assert!(fs.write("escape/new.txt", "pwned").is_err());
        assert!(!outside.path().join("new.txt").exists());
        assert!(fs.write("ok/link.txt", "overwrite").is_err());
        assert_eq!(std::fs::read_to_string(outside.path().join("secret.txt")).unwrap(), "TOP SECRET");
        // listing / writing / searching refuse a workspace that contains links
        assert!(fs.list().is_err());
        assert!(fs.search("SECRET", None, 5, true).is_err());
        // the regular file is still readable by path
        assert_eq!(fs.read("ok/file.txt").unwrap(), "fine");
        // swapping a directory for a symlink after the fact
        std::fs::remove_file(root.path().join("escape")).unwrap();
        std::fs::remove_file(root.path().join("ok/link.txt")).unwrap();
        std::fs::remove_file(root.path().join("passwd")).unwrap();
        std::fs::remove_dir_all(root.path().join("ok")).unwrap();
        symlink(outside.path(), root.path().join("ok")).unwrap();
        assert!(fs.read("ok/secret.txt").is_err());
        assert!(fs.write("ok/x.txt", "x").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn hard_links_and_special_files_are_refused() {
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "TOP SECRET").unwrap();
        let root = tempfile::tempdir().unwrap();
        let fs = ScopedFilesystem::open(root.path(), FsLimits::default()).unwrap();
        std::fs::hard_link(&secret, root.path().join("hard.txt")).unwrap();
        let e = fs.read("hard.txt").unwrap_err().to_string();
        assert!(e.contains("singly linked"), "{e}");
        assert!(fs.list().is_err());
        std::fs::remove_file(root.path().join("hard.txt")).unwrap();
        // a FIFO must not block the reader
        let fifo = root.path().join("pipe");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(fs.read("pipe").is_err());
        assert!(fs.list().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn disk_basics_modes_and_scope() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let fs = ScopedFilesystem::open(root.path(), FsLimits::default()).unwrap();
        fs.write("a/b/c.txt", "x").unwrap();
        assert_eq!(std::fs::read_to_string(root.path().join("a/b/c.txt")).unwrap(), "x");
        assert_eq!(std::fs::metadata(root.path().join("a/b/c.txt")).unwrap().permissions().mode() & 0o777, 0o600);
        let leftovers: Vec<_> = std::fs::read_dir(root.path().join("a/b")).unwrap().collect();
        assert_eq!(leftovers.len(), 1, "no temp files remain");
        assert!(fs.scope_id().starts_with("directory:"));
        let other = ScopedFilesystem::open(root.path(), FsLimits::default()).unwrap();
        assert_eq!(other.scope_id(), fs.scope_id());
        assert!(ScopedFilesystem::memory(FsLimits::default()).unwrap().scope_id().starts_with("memory:"));
        assert_ne!(ScopedFilesystem::memory(FsLimits::default()).unwrap().scope_id(), ScopedFilesystem::memory(FsLimits::default()).unwrap().scope_id());
        assert!(ScopedFilesystem::open(root.path().join("nope"), FsLimits::default()).is_err());
        assert!(ScopedFilesystem::open(root.path().join("a/b/c.txt"), FsLimits::default()).is_err());
        assert!(ScopedFilesystem::memory(FsLimits { max_entries: 0, ..FsLimits::default() }).is_err());
        // non UTF-8 content is reported, not lossy-converted
        std::fs::write(root.path().join("bin"), [0xff, 0xfe]).unwrap();
        assert!(fs.read("bin").unwrap_err().to_string().contains("UTF-8"));
        // oversized file placed outside the API
        std::fs::write(root.path().join("huge"), vec![b'a'; 70_000]).unwrap();
        assert!(fs.read("huge").is_err());
    }

    #[tokio::test]
    async fn tools_specs_effects_and_calls() {
        let fs = ScopedFilesystem::memory(small()).unwrap();
        let tools = fs.tools(true);
        let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap().clone();
        assert_eq!(tools.len(), 5);
        for n in ["fs_read", "fs_list", "fs_search"] {
            assert_eq!(by(n).effect(), ToolEffect::Pure);
            assert!(!by(n).requires_approval());
        }
        for n in ["fs_write", "fs_edit"] {
            assert_eq!(by(n).effect(), ToolEffect::NonIdempotent);
            assert!(by(n).requires_approval());
        }
        assert!(fs.tools(false).iter().all(|t| !t.requires_approval()));
        assert!(by("fs_write").tags().contains(&format!("approval_scope:{}", fs.scope_id())));
        let c = ToolContext::default();
        assert!(!by("fs_write").call(json!({"path": "x/y.md", "content": "hello hello"}), &c).await.unwrap().is_error);
        assert_eq!(by("fs_read").call(json!({"path": "x/y.md"}), &c).await.unwrap().content, "hello hello");
        assert_eq!(by("fs_list").call(json!({}), &c).await.unwrap().value.unwrap(), json!(["x/y.md"]));
        assert_eq!(by("fs_search").call(json!({"query": "hello"}), &c).await.unwrap().content, "x/y.md:1: hello hello");
        assert_eq!(by("fs_search").call(json!({"query": "nothing"}), &c).await.unwrap().content, "No matches.");
        let out = by("fs_edit").call(json!({"path": "x/y.md", "old": "hello", "new": "bye"}), &c).await.unwrap();
        assert!(out.is_error && out.content.contains("exactly one"));
        let out = by("fs_read").call(json!({"path": "../../etc/passwd"}), &c).await.unwrap();
        assert!(out.is_error);
        let out = by("fs_read").call(json!({"path": "/etc/passwd"}), &c).await.unwrap();
        assert!(out.is_error);
        assert!(by("fs_read").call(json!({}), &c).await.is_err());
    }
}
