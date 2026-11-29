//! Skills: text-only instruction bundles loaded on demand (progressive disclosure).
//!
//! A skill is a directory with `SKILL.md` (front matter + markdown) and optional text
//! resources. Skills never carry code: resources must be text files, scripts are refused, and a
//! skill cannot add tools (it may only *name* the tools it expects; the loader reports which of
//! them the agent actually has).
//!
//! Two on-disk layouts are supported, both ported from the Python SDK:
//!
//! * `nexura` (default): line based front matter: `key: value`, `[a, b]` lists and `- item`
//!   block lists. YAML block scalars (`>` / `|`) are refused. Keys other than
//!   `name`, `description` and `tools` land in `metadata`.
//! * `agent-skills` (the open Agent Skills layout used by [`SkillLibrary::from_directory`]): a
//!   stricter YAML subset: plain / `"double"` / `'single'` quoted scalars, folded and literal
//!   blocks, and a one-level `metadata:` map of strings. Tags, anchors, aliases and flow
//!   collections are rejected. The skill name must equal its directory name.
//!
//! Progressive disclosure: the system prompt only carries [`SkillLibrary::catalog`] (names and
//! one-line descriptions); the `load_skill` tool returns the instructions; with
//! `progressive = true` resources are listed and fetched one by one with `read_skill_resource`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use parking_lot::RwLock;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::error::{Result, ToolsError};
use crate::pyjson::{dumps_sorted, is_line_break, splitlines};

/// Largest total skill size (UTF-8 bytes of the canonical form).
pub const MAX_SKILL_BYTES: usize = 64 * 1024;
/// Longest description of a `nexura` skill.
pub const MAX_DESCRIPTION_CHARS: usize = 300;
/// The only resource file types a skill may carry.
pub const TEXT_SUFFIXES: &[&str] = &[".md", ".markdown", ".txt", ".text", ".rst", ".json", ".yaml", ".yml", ".toml", ".csv", ".tsv", ".xml", ".html", ".htm"];
/// Export format identifier.
pub const EXPORT_FORMAT: &str = "nexura-skills/1";
const MAX_ENTRIES: usize = 256;
const MAX_DEPTH: usize = 16;

fn sk(msg: impl Into<String>) -> ToolsError {
    ToolsError::Skill(msg.into())
}

fn name_re() -> &'static Regex {
    static R: once_cell::sync::Lazy<Regex> = once_cell::sync::Lazy::new(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").unwrap());
    &R
}

fn check_name(name: &str) -> Result<&str> {
    if !name_re().is_match(name) {
        return Err(sk(format!("invalid skill name '{name}': use 1-64 lowercase letters, digits, '-' or '_'")));
    }
    Ok(name)
}

/// Skill layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkillFormat {
    /// The Nexura layout.
    #[default]
    Nexura,
    /// The stricter Agent Skills layout.
    AgentSkills,
}

impl SkillFormat {
    fn as_str(self) -> &'static str {
        match self {
            SkillFormat::Nexura => "nexura",
            SkillFormat::AgentSkills => "agent-skills",
        }
    }
    fn parse(s: &str) -> Result<Self> {
        match s {
            "nexura" => Ok(SkillFormat::Nexura),
            "agent-skills" => Ok(SkillFormat::AgentSkills),
            _ => Err(sk("skill format must be 'nexura' or 'agent-skills'")),
        }
    }
}

/// Input of [`Skill::new`].
#[derive(Debug, Clone, Default)]
pub struct SkillSpec {
    /// Name (`^[a-z0-9][a-z0-9_-]{0,63}$`).
    pub name: String,
    /// One-line description (300 chars; 1024 for Agent Skills).
    pub description: String,
    /// Markdown instructions.
    pub instructions: String,
    /// Names of the tools the skill expects.
    pub tools: Vec<String>,
    /// Text resources by name.
    pub resources: BTreeMap<String, String>,
    /// Free-form metadata (strings, lists of strings, or a string map).
    pub metadata: Map<String, Value>,
    /// Layout.
    pub format: SkillFormat,
}

/// One validated skill version's content.
#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    name: String,
    description: String,
    instructions: String,
    tools: Vec<String>,
    resources: BTreeMap<String, String>,
    metadata: Map<String, Value>,
    format: SkillFormat,
}

fn resource_part_re() -> &'static Regex {
    static R: once_cell::sync::Lazy<Regex> = once_cell::sync::Lazy::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$").unwrap());
    &R
}

impl Skill {
    /// Validate and build a skill.
    pub fn new(spec: SkillSpec) -> Result<Self> {
        let SkillSpec { name, description, instructions, tools, resources, metadata, format } = spec;
        check_name(&name)?;
        let standard = format == SkillFormat::AgentSkills;
        if standard && !Regex::new(r"^[a-z0-9]+(?:-[a-z0-9]+)*$").unwrap().is_match(&name) {
            return Err(sk("Agent Skills names must use lowercase alphanumerics and single hyphens"));
        }
        if description.trim().is_empty() {
            return Err(sk(format!("skill '{name}' needs a one-line description")));
        }
        let limit = if standard { 1024 } else { MAX_DESCRIPTION_CHARS };
        if description.chars().count() > limit || description.chars().any(is_line_break) {
            return Err(sk(format!("skill '{name}': the description must be one line of at most {limit} characters")));
        }
        if instructions.trim().is_empty() {
            return Err(sk(format!("skill '{name}' has no instructions")));
        }
        if tools.iter().any(|t| t.trim().is_empty()) {
            return Err(sk(format!("skill '{name}' lists an empty tool name")));
        }
        for (key, value) in &resources {
            let parts: Vec<&str> = if standard { key.split('/').collect() } else { vec![key.as_str()] };
            if !parts.iter().all(|p| resource_part_re().is_match(p)) || key.split('/').any(|p| p == "." || p == "..") {
                return Err(sk(format!("skill '{name}': invalid resource name '{key}'")));
            }
            if key.eq_ignore_ascii_case("skill.md") {
                return Err(sk(format!("skill '{name}': a resource cannot be named '{key}' (the skill itself)")));
            }
            let lower = key.to_lowercase();
            if !TEXT_SUFFIXES.iter().any(|s| lower.ends_with(s)) {
                return Err(sk(format!(
                    "skill '{name}': resource '{key}' is not a text file (allowed: {}); skills hold text only, so code that looks like a script must become a tool instead",
                    TEXT_SUFFIXES.join(", ")
                )));
            }
            if value.chars().any(|c| (c as u32) < 32 && !matches!(c, '\t' | '\n' | '\r')) {
                return Err(sk(format!("skill '{name}': resource '{key}' contains control characters; skills hold plain text only")));
            }
            if value.trim_start_matches('\u{feff}').starts_with("#!") {
                return Err(sk(format!("skill '{name}': resource '{key}' starts with '#!' (a script); skills hold text only")));
            }
        }
        let skill = Self { name, description, instructions, tools, resources, metadata, format };
        if skill.size_bytes() > MAX_SKILL_BYTES {
            return Err(sk(format!("skill '{}' is {} bytes; the limit is {MAX_SKILL_BYTES}", skill.name, skill.size_bytes())));
        }
        Ok(skill)
    }

    /// Name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// One-line description.
    pub fn description(&self) -> &str {
        &self.description
    }
    /// Markdown instructions.
    pub fn instructions(&self) -> &str {
        &self.instructions
    }
    /// Tool names the skill expects.
    pub fn tools(&self) -> &[String] {
        &self.tools
    }
    /// Text resources.
    pub fn resources(&self) -> &BTreeMap<String, String> {
        &self.resources
    }
    /// Metadata.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }
    /// Layout.
    pub fn format(&self) -> SkillFormat {
        self.format
    }

    fn canonical(&self) -> String {
        let mut m = json!({
            "name": self.name,
            "description": self.description,
            "instructions": self.instructions,
            "tools": self.tools,
            "resources": self.resources,
            "metadata": self.metadata,
        });
        if self.format != SkillFormat::Nexura {
            m["format"] = json!(self.format.as_str());
        }
        dumps_sorted(&m)
    }

    /// Total UTF-8 size of everything the skill holds.
    pub fn size_bytes(&self) -> usize {
        self.canonical().len()
    }

    /// Content digest (identical to the Python SDK's `Skill.sha256`).
    pub fn sha256(&self) -> String {
        nexura_core::canonical::sha256_hex(self.canonical().as_bytes())
    }

    fn to_export(&self) -> Value {
        let mut v = json!({
            "name": self.name, "description": self.description, "instructions": self.instructions,
            "tools": self.tools, "resources": self.resources, "metadata": self.metadata,
        });
        if self.format != SkillFormat::Nexura {
            v["format"] = json!(self.format.as_str());
        }
        v
    }

    /// Parse a `SKILL.md`. `name` overrides the front matter name.
    pub fn from_markdown(text: &str, resources: BTreeMap<String, String>, name: Option<&str>, format: SkillFormat) -> Result<Self> {
        if text.len() > MAX_SKILL_BYTES {
            return Err(sk(format!("SKILL.md is larger than {MAX_SKILL_BYTES} bytes")));
        }
        if format == SkillFormat::AgentSkills {
            let (fields, instructions) = parse_agent_frontmatter(text).map_err(|e| sk(format!("invalid Agent Skills front matter: {e}")))?;
            if let Some(Value::String(c)) = fields.get("compatibility") {
                if !(1..=500).contains(&c.chars().count()) {
                    return Err(sk("compatibility must contain 1-500 characters"));
                }
            }
            let description = fields.get("description").and_then(Value::as_str).map(|d| splitlines(d).join(" ")).unwrap_or_default();
            let metadata: Map<String, Value> = fields.iter().filter(|(k, _)| !matches!(k.as_str(), "name" | "description")).map(|(k, v)| (k.clone(), v.clone())).collect();
            return Self::new(SkillSpec {
                name: name.map(str::to_string).unwrap_or_else(|| fields.get("name").and_then(Value::as_str).unwrap_or("").to_string()),
                description,
                instructions,
                tools: Vec::new(),
                resources,
                metadata,
                format,
            });
        }
        enum Front {
            Text(String),
            List(Vec<String>),
        }
        let mut front: Vec<(String, Front)> = Vec::new();
        let lines = splitlines(text.trim_start_matches('\u{feff}'));
        let mut body = text.to_string();
        if lines.first().is_some_and(|l| l.trim() == "---") {
            let mut current: Option<String> = None;
            let mut items: Vec<String> = Vec::new();
            let mut closed = false;
            let block = Regex::new(r"^[>|][+-]?[0-9]?$").unwrap();
            for (index, line) in lines.iter().enumerate().skip(1) {
                if line.trim() == "---" {
                    body = lines[index + 1..].join("\n");
                    closed = true;
                    break;
                }
                if line.starts_with([' ', '\t']) && !line.trim().is_empty() {
                    let item = line.trim();
                    let ok = match current.as_ref().and_then(|c| front.iter().find(|(k, _)| k == c)) {
                        Some((_, Front::Text(s))) => s.is_empty(),
                        Some((_, Front::List(l))) => *l == items,
                        None => false,
                    };
                    if !ok || !item.starts_with('-') {
                        return Err(sk(format!("SKILL.md front matter line '{item}' is not supported: use single-line 'key: value', '[a, b]' or '- item' lists")));
                    }
                    items.push(item[1..].trim().trim_matches(['\'', '"']).to_string());
                    let key = current.clone().expect("checked above");
                    front.retain(|(k, _)| *k != key);
                    front.push((key, Front::List(items.clone())));
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if !k.trim().is_empty() {
                        let key = k.trim().to_lowercase();
                        items = Vec::new();
                        let value = v.trim();
                        if block.is_match(value) {
                            return Err(sk(format!("SKILL.md front matter key '{key}' uses a YAML block marker ('{value}'), which is not supported; write the value on one line")));
                        }
                        current = Some(key.clone());
                        front.retain(|(k, _)| *k != key);
                        front.push((key, Front::Text(value.to_string())));
                    }
                }
            }
            if !closed {
                return Err(sk("SKILL.md front matter has no closing '---'"));
            }
        }
        let text_of = |key: &str| -> Result<String> {
            match front.iter().find(|(k, _)| k == key) {
                None => Ok(String::new()),
                Some((_, Front::Text(s))) => Ok(s.trim_matches(['\'', '"']).to_string()),
                Some(_) => Err(sk(format!("SKILL.md front matter '{key}' must be a single line of text"))),
            }
        };
        let tools: Vec<String> = match front.iter().find(|(k, _)| k == "tools") {
            Some((_, Front::List(l))) => l.clone(),
            Some((_, Front::Text(s))) => s.trim_matches(['[', ']']).split(',').map(|t| t.trim().trim_matches(['\'', '"']).to_string()).filter(|t| !t.is_empty()).collect(),
            None => Vec::new(),
        };
        let metadata: Map<String, Value> = front
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "name" | "description" | "tools"))
            .map(|(k, v)| (k.clone(), match v { Front::Text(s) => json!(s), Front::List(l) => json!(l) }))
            .collect();
        Self::new(SkillSpec {
            name: match name {
                Some(n) if !n.is_empty() => n.to_string(),
                _ => text_of("name")?,
            },
            description: text_of("description")?,
            instructions: body.trim().to_string(),
            tools,
            resources,
            metadata,
            format: SkillFormat::Nexura,
        })
    }

    /// Load `path/SKILL.md` plus the text files beside it. Files with a script suffix, hidden
    /// files, symlinks, subdirectories (nexura layout) and oversized files are refused, not
    /// skipped, so a copied skill that ships code is noticed.
    pub fn from_directory(path: impl AsRef<Path>, format: SkillFormat) -> Result<Self> {
        let root = path.as_ref();
        if format == SkillFormat::AgentSkills {
            let mut texts = dirload::snapshot_skill(root, MAX_SKILL_BYTES, TEXT_SUFFIXES).map_err(|e| sk(format!("cannot load skill directory: {e}")))?;
            let md = texts.remove("SKILL.md").ok_or_else(|| sk("skill directory has no SKILL.md"))?;
            let skill = Self::from_markdown(&md, texts, None, format)?;
            let dir_name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if skill.name != dir_name {
                return Err(sk("Agent Skills name must match its directory name"));
            }
            return Ok(skill);
        }
        let skill_md = root.join("SKILL.md");
        let md = std::fs::symlink_metadata(&skill_md).map_err(|_| sk(format!("{} has no SKILL.md", root.display())))?;
        if md.file_type().is_symlink() || !md.is_file() {
            return Err(sk(format!("{} has no SKILL.md (a symlinked SKILL.md is refused)", root.display())));
        }
        let mut entries: Vec<_> = std::fs::read_dir(root).map_err(|e| sk(format!("cannot read {}: {e}", root.display())))?.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        let mut resources = BTreeMap::new();
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == "SKILL.md" {
                continue;
            }
            if name.starts_with('.') {
                return Err(sk(format!("{}: hidden files are not allowed in a skill; remove it", entry.path().display())));
            }
            let md = std::fs::symlink_metadata(entry.path()).map_err(|e| sk(e.to_string()))?;
            if md.file_type().is_symlink() || !md.is_file() {
                return Err(sk(format!("{}: skills may contain only plain text files", entry.path().display())));
            }
            let lower = name.to_lowercase();
            if !TEXT_SUFFIXES.iter().any(|s| lower.ends_with(s)) {
                return Err(sk(format!("{}: scripts are not allowed in a skill; only text files ({}) are, and code must become a tool", entry.path().display(), TEXT_SUFFIXES.join(", "))));
            }
            if md.len() as usize > MAX_SKILL_BYTES {
                return Err(sk(format!("{} is larger than {MAX_SKILL_BYTES} bytes", entry.path().display())));
            }
            let text = std::fs::read(entry.path()).map_err(|e| sk(e.to_string()))?;
            resources.insert(name, String::from_utf8(text).map_err(|_| sk(format!("{} is not UTF-8 text", entry.path().display())))?);
        }
        let text = std::fs::read(&skill_md).map_err(|e| sk(e.to_string()))?;
        let text = String::from_utf8(text).map_err(|_| sk("SKILL.md is not UTF-8 text"))?;
        Self::from_markdown(&text, resources, None, SkillFormat::Nexura)
    }
}

// ---------------------------------------------------------------------------------------
// Agent Skills front matter (strict YAML subset)
// ---------------------------------------------------------------------------------------

fn scalar(raw: &str) -> std::result::Result<String, String> {
    let raw = raw.trim();
    if raw.starts_with('"') {
        let mut de = serde_json::Deserializer::from_str(raw).into_iter::<Value>();
        let value = de.next().ok_or("expected a quoted string")?.map_err(|e| e.to_string())?;
        let end = de.byte_offset();
        let rest = raw[end..].trim();
        match value {
            Value::String(s) if rest.is_empty() || rest.starts_with('#') => Ok(s),
            _ => Err("expected a quoted string".into()),
        }
    } else if raw.starts_with('\'') {
        let re = Regex::new(r"^'((?:[^']|'')*)'\s*(?:#.*)?$").unwrap();
        let caps = re.captures(raw).ok_or("unterminated single-quoted string")?;
        Ok(caps[1].replace("''", "'"))
    } else if raw.starts_with(['!', '&', '*', '[', '{', '@', '`', '%']) {
        Err("YAML tags, anchors, aliases and flow collections are unsupported".into())
    } else {
        let cut = Regex::new(r"\s+#").unwrap().split(raw).next().unwrap_or("").trim_end().to_string();
        Ok(cut)
    }
}

/// Parse the strict front matter; returns the fields and the body.
fn parse_agent_frontmatter(text: &str) -> std::result::Result<(Map<String, Value>, String), String> {
    let lines = splitlines(text.trim_start_matches('\u{feff}'));
    if lines.first() != Some(&"---") {
        return Err("Agent Skills require opening YAML '---' front matter.".into());
    }
    let end = lines.iter().skip(1).position(|l| *l == "---").map(|p| p + 1).ok_or("Front matter has no closing '---'.")?;
    let key_re = Regex::new(r"^([a-z][a-z0-9-]*):\s*(.*)$").unwrap();
    let meta_re = Regex::new(r"^  ([A-Za-z0-9_.-]+):\s*(.*)$").unwrap();
    let mut front = Map::new();
    let mut index = 1;
    while index < end {
        let line = lines[index];
        index += 1;
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let caps = key_re.captures(line).filter(|c| !front.contains_key(&c[1])).ok_or("Invalid or duplicate front matter key.")?;
        let (key, raw) = (caps[1].to_string(), caps[2].to_string());
        if key == "metadata" {
            if !raw.is_empty() && !raw.starts_with('#') {
                return Err("metadata must be an indented string mapping.".into());
            }
            let mut values = Map::new();
            while index < end && lines[index].starts_with("  ") {
                let item = meta_re.captures(lines[index]).filter(|c| !values.contains_key(&c[1])).ok_or("Invalid or duplicate metadata entry.")?;
                values.insert(item[1].to_string(), Value::String(scalar(&item[2])?));
                index += 1;
            }
            front.insert(key, Value::Object(values));
        } else if matches!(raw.as_str(), ">" | ">-" | ">+" | "|" | "|-" | "|+") {
            let mut block: Vec<&str> = Vec::new();
            while index < end && (lines[index].trim().is_empty() || lines[index].starts_with("  ")) {
                block.push(if lines[index].is_empty() { "" } else { &lines[index][2..] });
                index += 1;
            }
            front.insert(key, Value::String(block.join(if raw.starts_with('>') { " " } else { "\n" }).trim().to_string()));
        } else {
            front.insert(key, Value::String(scalar(&raw)?));
        }
    }
    Ok((front, lines[end + 1..].join("\n").trim().to_string()))
}

// ---------------------------------------------------------------------------------------
// Bounded read-only directory snapshots
// ---------------------------------------------------------------------------------------

mod dirload {
    use std::collections::BTreeMap;
    use std::path::{Component, Path, PathBuf};

    #[cfg(unix)]
    pub(super) fn snapshot_skill(root: &Path, file_limit: usize, suffixes: &[&str]) -> std::result::Result<BTreeMap<String, String>, String> {
        imp::snapshot_skill(root, file_limit, suffixes)
    }

    #[cfg(not(unix))]
    pub(super) fn snapshot_skill(_root: &Path, _file_limit: usize, _suffixes: &[&str]) -> std::result::Result<BTreeMap<String, String>, String> {
        Err("directory skills require a Unix platform".into())
    }

    #[allow(dead_code)]
    pub(super) fn absolute(path: &Path) -> std::result::Result<PathBuf, String> {
        let abs = std::path::absolute(path).map_err(|e| e.to_string())?;
        if abs.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err("skill directory paths cannot contain '..'".into());
        }
        Ok(abs)
    }

    #[cfg(unix)]
    mod imp {
        use std::collections::BTreeMap;
        use std::fs;
        use std::io::Read;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        use std::path::{Path, PathBuf};

        use super::absolute;

        const MAX_ENTRIES: usize = super::super::MAX_ENTRIES;
        const MAX_DEPTH: usize = super::super::MAX_DEPTH;

        fn plain(md: &fs::Metadata) -> std::result::Result<(), String> {
            if md.file_type().is_symlink() {
                return Err("skill directories refuse symlinks".into());
            }
            if !(md.is_dir() || (md.is_file() && md.nlink() == 1)) {
                return Err("skills require ordinary directories and singly linked files".into());
            }
            Ok(())
        }

        fn checked_directory(path: &Path) -> std::result::Result<PathBuf, String> {
            let abs = absolute(path)?;
            let mut cur = PathBuf::new();
            for comp in abs.components() {
                cur.push(comp);
                let md = fs::symlink_metadata(&cur).map_err(|e| e.to_string())?;
                plain(&md)?;
                if !md.is_dir() {
                    return Err("a skill directory component is not a directory".into());
                }
            }
            Ok(abs)
        }

        pub(super) fn entries(path: &Path) -> std::result::Result<Vec<(PathBuf, fs::Metadata)>, String> {
            let dir = checked_directory(path)?;
            let mut out = Vec::new();
            for e in fs::read_dir(&dir).map_err(|e| e.to_string())? {
                let e = e.map_err(|e| e.to_string())?;
                if out.len() >= MAX_ENTRIES {
                    return Err("skill directories may contain at most 256 entries".into());
                }
                let md = fs::symlink_metadata(e.path()).map_err(|e| e.to_string())?;
                plain(&md)?;
                out.push((e.path(), md));
            }
            out.sort_by(|a, b| a.0.file_name().cmp(&b.0.file_name()));
            Ok(out)
        }

        fn read_file(path: &Path, expected: &fs::Metadata, limit: usize) -> std::result::Result<Vec<u8>, String> {
            checked_directory(path.parent().ok_or("no parent")?)?;
            let current = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
            plain(&current)?;
            if (current.dev(), current.ino()) != (expected.dev(), expected.ino()) {
                return Err("skill file changed during discovery".into());
            }
            let file = fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path).map_err(|e| e.to_string())?;
            let opened = file.metadata().map_err(|e| e.to_string())?;
            if !opened.is_file() || opened.nlink() != 1 || (opened.dev(), opened.ino()) != (current.dev(), current.ino()) {
                return Err("opened skill file differs from its lstat identity".into());
            }
            let mut data = Vec::new();
            file.take(limit as u64 + 1).read_to_end(&mut data).map_err(|e| e.to_string())?;
            if data.len() > limit {
                return Err("skill file size cap exceeded".into());
            }
            Ok(data)
        }

        pub(super) fn snapshot_skill(root: &Path, file_limit: usize, suffixes: &[&str]) -> std::result::Result<BTreeMap<String, String>, String> {
            let root = checked_directory(root)?;
            struct Walk {
                file_limit: usize,
                total_limit: usize,
                count: usize,
                total: usize,
                inv: BTreeMap<String, (PathBuf, fs::Metadata)>,
            }
            let mut w = Walk { file_limit, total_limit: file_limit * 4, count: 0, total: 0, inv: BTreeMap::new() };
            fn walk(dir: &Path, prefix: &str, depth: usize, w: &mut Walk) -> std::result::Result<(), String> {
                if depth > MAX_DEPTH {
                    return Err("skill directory depth cap exceeded".into());
                }
                for (path, md) in entries(dir)? {
                    w.count += 1;
                    let relative = format!("{prefix}{}", path.file_name().unwrap().to_string_lossy());
                    if w.count > MAX_ENTRIES {
                        return Err("a skill may contain at most 256 entries".into());
                    }
                    if relative.chars().count() > 1024 || relative.split('/').count() > MAX_DEPTH {
                        return Err("skill resource path length or depth cap exceeded".into());
                    }
                    if relative.chars().any(|c| c == '\\' || c == ':' || c == '\0') {
                        return Err("invalid skill resource path".into());
                    }
                    if md.is_dir() {
                        walk(&path, &format!("{relative}/"), depth + 1, w)?;
                    } else {
                        w.total += md.len() as usize;
                        if md.len() as usize > w.file_limit || w.total > w.total_limit {
                            return Err("skill size cap exceeded".into());
                        }
                        w.inv.insert(relative, (path, md));
                    }
                }
                Ok(())
            }
            walk(&root, "", 0, &mut w)?;
            let Walk { inv: inventory, mut total, total_limit, .. } = w;
            if !inventory.contains_key("SKILL.md") {
                return Err("skill directory has no regular SKILL.md".into());
            }
            let mut result = BTreeMap::new();
            for (name, (path, md)) in &inventory {
                let lower = name.to_lowercase();
                if name == "SKILL.md" || (!name.starts_with("scripts/") && suffixes.iter().any(|s| lower.ends_with(s))) {
                    let data = read_file(path, md, file_limit)?;
                    total = total + data.len() - md.len() as usize;
                    if total > total_limit {
                        return Err("skill total size cap exceeded during loading".into());
                    }
                    result.insert(name.clone(), String::from_utf8(data).map_err(|_| format!("{name} is not UTF-8 text"))?);
                }
            }
            Ok(result)
        }
    }

    /// Immediate child directories of `path`, sorted, checked without following links.
    #[cfg(unix)]
    pub(super) fn child_dirs(path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
        Ok(imp::entries(path)?.into_iter().filter(|(_, m)| m.is_dir()).map(|(p, _)| p).collect())
    }

    #[cfg(not(unix))]
    pub(super) fn child_dirs(_path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
        Err("directory skills require a Unix platform".into())
    }
}

// ---------------------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------------------

/// A stored skill version.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillVersion {
    /// The skill content.
    pub skill: Skill,
    /// Version number (never reused).
    pub version: u32,
    /// Labels pointing at this version.
    pub labels: Vec<String>,
}

#[derive(Default)]
struct LibState {
    versions: BTreeMap<String, Vec<SkillVersion>>,
    next: BTreeMap<String, u32>,
}

/// Versioned skills by name with labels (`latest` always on the newest). Cloning shares the
/// state, so tools built from a library see later additions.
#[derive(Clone, Default)]
pub struct SkillLibrary {
    state: Arc<RwLock<LibState>>,
}

fn move_labels(versions: &[SkillVersion], wanted: &[String]) -> Vec<SkillVersion> {
    versions.iter().map(|v| SkillVersion { skill: v.skill.clone(), version: v.version, labels: v.labels.iter().filter(|x| !wanted.contains(x)).cloned().collect() }).collect()
}

impl std::fmt::Debug for SkillLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillLibrary").field("names", &self.names()).finish()
    }
}

impl SkillLibrary {
    /// Empty library.
    pub fn new() -> Self {
        Self::default()
    }

    /// Library of the given skills.
    pub fn with_skills(skills: impl IntoIterator<Item = Skill>) -> Result<Self> {
        let lib = Self::new();
        for s in skills {
            lib.add(s, &[])?;
        }
        Ok(lib)
    }

    /// Load a directory of Agent Skills (each immediate subdirectory containing `SKILL.md`), in
    /// sorted order, without execution. Symlinks and special files are refused. No home
    /// directory discovery and no network access.
    pub fn from_directory(path: impl AsRef<Path>) -> Result<Self> {
        let dirs = dirload::child_dirs(path.as_ref()).map_err(|e| sk(format!("cannot load skill library: {e}")))?;
        let lib = Self::new();
        let mut loaded = Vec::new();
        for d in dirs {
            if std::fs::symlink_metadata(d.join("SKILL.md")).is_ok() {
                loaded.push(Skill::from_directory(&d, SkillFormat::AgentSkills)?);
            }
        }
        for s in loaded {
            lib.add(s, &[])?;
        }
        Ok(lib)
    }

    /// Add every `*/SKILL.md` folder directly under `path` (nexura layout), all or nothing.
    pub fn add_directory(&self, path: impl AsRef<Path>) -> Result<Vec<SkillVersion>> {
        let root = path.as_ref();
        let mut children: Vec<PathBuf> = std::fs::read_dir(root).map_err(|e| sk(format!("cannot read skills directory {}: {e}", root.display())))?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        children.sort();
        let folders: Vec<&PathBuf> = children.iter().filter(|c| c.is_dir() && c.join("SKILL.md").is_file()).collect();
        let loaded = folders.iter().map(|c| Skill::from_directory(c, SkillFormat::Nexura)).collect::<Result<Vec<_>>>()?;
        loaded.into_iter().map(|s| self.add(s, &[])).collect()
    }

    /// Store a new version (the same content as the newest returns it); `latest` moves to it.
    pub fn add(&self, skill: Skill, labels: &[&str]) -> Result<SkillVersion> {
        let mut wanted: Vec<String> = Vec::new();
        for l in labels.iter().copied().chain(["latest"]) {
            check_name(l)?;
            if !wanted.iter().any(|w| w == l) {
                wanted.push(l.to_string());
            }
        }
        let mut st = self.state.write();
        let existing = st.versions.get(skill.name()).cloned().unwrap_or_default();
        if let Some(newest) = existing.last() {
            if newest.skill.sha256() == skill.sha256() {
                if wanted.iter().all(|w| newest.labels.contains(w)) {
                    return Ok(newest.clone());
                }
                let mut kept = move_labels(&existing[..existing.len() - 1], &wanted);
                let mut labels = newest.labels.clone();
                for w in &wanted {
                    if !labels.contains(w) {
                        labels.push(w.clone());
                    }
                }
                let updated = SkillVersion { skill: newest.skill.clone(), version: newest.version, labels };
                kept.push(updated.clone());
                st.versions.insert(skill.name().to_string(), kept);
                return Ok(updated);
            }
        }
        let mut kept = move_labels(&existing, &wanted);
        let number = st.next.get(skill.name()).copied().unwrap_or(1).max(existing.len() as u32 + 1);
        let created = SkillVersion { skill: skill.clone(), version: number, labels: wanted };
        kept.push(created.clone());
        st.versions.insert(skill.name().to_string(), kept);
        st.next.insert(skill.name().to_string(), number + 1);
        Ok(created)
    }

    /// Delete all versions of `name`, or only `version`; returns how many were removed.
    pub fn remove(&self, name: &str, version: Option<u32>) -> Result<usize> {
        let found = self.versions(name)?;
        let mut st = self.state.write();
        let Some(v) = version else {
            st.versions.remove(name);
            return Ok(found.len());
        };
        if !found.iter().any(|x| x.version == v) {
            return Err(sk(format!("skill '{name}' has no version {v}")));
        }
        let mut rest: Vec<SkillVersion> = found.into_iter().filter(|x| x.version != v).collect();
        if rest.is_empty() {
            st.versions.remove(name);
            return Ok(1);
        }
        if !rest.iter().any(|x| x.labels.iter().any(|l| l == "latest")) {
            rest.last_mut().expect("non-empty").labels.push("latest".into());
        }
        st.versions.insert(name.to_string(), rest);
        Ok(1)
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<String> {
        self.state.read().versions.keys().cloned().collect()
    }

    /// Names with a version carrying `label`.
    pub fn names_with_label(&self, label: &str) -> Vec<String> {
        self.state.read().versions.iter().filter(|(_, vs)| vs.iter().any(|v| v.labels.iter().any(|l| l == label))).map(|(n, _)| n.clone()).collect()
    }

    /// All versions of `name`, oldest first.
    pub fn versions(&self, name: &str) -> Result<Vec<SkillVersion>> {
        check_name(name)?;
        self.state.read().versions.get(name).filter(|v| !v.is_empty()).cloned().ok_or_else(|| sk(format!("unknown skill '{name}'")))
    }

    /// The skill at `version`, or the one carrying `label` (default `latest`).
    pub fn get(&self, name: &str, label: Option<&str>, version: Option<u32>) -> Result<Skill> {
        let found = self.versions(name)?;
        if let Some(v) = version {
            return found.into_iter().find(|x| x.version == v).map(|x| x.skill).ok_or_else(|| sk(format!("skill '{name}' has no version {v}")));
        }
        let label = label.unwrap_or("latest");
        found.into_iter().find(|x| x.labels.iter().any(|l| l == label)).map(|x| x.skill).ok_or_else(|| sk(format!("skill '{name}' has no label '{label}'")))
    }

    /// Point `label` at `version`; other versions lose it. `latest` is reserved for the newest.
    pub fn set_label(&self, name: &str, label: &str, version: u32) -> Result<()> {
        check_name(label)?;
        let found = self.versions(name)?;
        if !found.iter().any(|v| v.version == version) {
            return Err(sk(format!("skill '{name}' has no version {version}")));
        }
        let newest = found.last().expect("non-empty").version;
        if label == "latest" && version != newest {
            return Err(sk(format!("skill '{name}': 'latest' always points at the newest version ({newest}); use another label to pin version {version}")));
        }
        let updated = found
            .into_iter()
            .map(|v| {
                let mut labels: Vec<String> = v.labels.iter().filter(|x| *x != label).cloned().collect();
                if v.version == version {
                    labels.push(label.to_string());
                }
                SkillVersion { skill: v.skill, version: v.version, labels }
            })
            .collect();
        self.state.write().versions.insert(name.to_string(), updated);
        Ok(())
    }

    /// Names and one-line descriptions for an agent's instructions (`heading` defaults to
    /// "Available skills").
    pub fn catalog(&self, label: Option<&str>, heading: Option<&str>) -> String {
        let label = label.unwrap_or("latest");
        let mut lines = vec![format!("{} (call load_skill(name) to read one before using it):", heading.unwrap_or("Available skills"))];
        for name in self.names_with_label(label) {
            if let Ok(s) = self.get(&name, Some(label), None) {
                lines.push(format!("- {}: {}", s.name(), s.description()));
            }
        }
        lines.join("\n")
    }

    /// The text `load_skill` returns: instructions, resources (inline, or listed when
    /// `progressive`) and which expected tools are available.
    pub fn render(&self, name: &str, label: Option<&str>, available_tools: &[String], progressive: bool) -> Result<String> {
        let skill = self.get(name, label, None)?;
        let have: BTreeSet<&String> = available_tools.iter().collect();
        let mut parts = vec![format!("# Skill: {}", skill.name()), skill.instructions().to_string()];
        if !skill.tools().is_empty() {
            let ok: Vec<&String> = skill.tools().iter().filter(|t| have.contains(t)).collect();
            let missing: Vec<&String> = skill.tools().iter().filter(|t| !have.contains(t)).collect();
            let mut line = format!("Tools this skill uses: {}.", if ok.is_empty() { "none available".to_string() } else { ok.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ") });
            if !missing.is_empty() {
                line.push_str(&format!(" Not available to you: {} (do not pretend to call them).", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
            }
            parts.push(line);
        }
        for (key, value) in skill.resources() {
            parts.push(if progressive { format!("Resource available via read_skill_resource: {key}") } else { format!("## Resource: {key}\n{value}") });
        }
        Ok(parts.join("\n\n"))
    }

    /// Everything as a JSON value (text only), for persistence; restore with
    /// [`import_versions`](Self::import_versions).
    pub fn export(&self) -> Value {
        let st = self.state.read();
        let mut skills = Map::new();
        for (name, versions) in &st.versions {
            skills.insert(
                name.clone(),
                json!({
                    "next_version": st.next.get(name).copied().unwrap_or(versions.len() as u32 + 1),
                    "versions": versions.iter().map(|v| json!({"version": v.version, "labels": v.labels, "skill": v.skill.to_export()})).collect::<Vec<_>>(),
                }),
            );
        }
        json!({"format": EXPORT_FORMAT, "skills": skills})
    }

    /// Restore skills from [`export`](Self::export) output, all or nothing; returns the names
    /// added. A name already present is an error unless `replace`.
    pub fn import_versions(&self, data: &Value, replace: bool) -> Result<Vec<String>> {
        let malformed = |what: &str| sk(format!("malformed skills export: {what}"));
        if data.get("format").and_then(Value::as_str) != Some(EXPORT_FORMAT) {
            return Err(sk(format!("unsupported skills export format {}", data.get("format").map_or("null".to_string(), |v| v.to_string()))));
        }
        let skills = data.get("skills").and_then(Value::as_object).ok_or_else(|| malformed("skills"))?;
        let mut parsed: BTreeMap<String, (Vec<SkillVersion>, u32)> = BTreeMap::new();
        for (name, entry) in skills {
            check_name(name)?;
            let mut versions: Vec<SkillVersion> = Vec::new();
            let mut seen: BTreeSet<String> = BTreeSet::new();
            for raw in entry.get("versions").and_then(Value::as_array).ok_or_else(|| malformed("versions"))? {
                let s = raw.get("skill").ok_or_else(|| malformed("skill"))?;
                let strs = |k: &str| -> Result<Vec<String>> { s.get(k).and_then(Value::as_array).map_or(Ok(Vec::new()), |a| a.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| malformed(k))).collect()) };
                let resources: BTreeMap<String, String> = s
                    .get("resources")
                    .and_then(Value::as_object)
                    .map_or(Ok(BTreeMap::new()), |m| m.iter().map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())).ok_or_else(|| malformed("resources"))).collect())?;
                let skill = Skill::new(SkillSpec {
                    name: s.get("name").and_then(Value::as_str).ok_or_else(|| malformed("name"))?.to_string(),
                    description: s.get("description").and_then(Value::as_str).ok_or_else(|| malformed("description"))?.to_string(),
                    instructions: s.get("instructions").and_then(Value::as_str).ok_or_else(|| malformed("instructions"))?.to_string(),
                    tools: strs("tools")?,
                    resources,
                    metadata: s.get("metadata").and_then(Value::as_object).cloned().unwrap_or_default(),
                    format: SkillFormat::parse(s.get("format").and_then(Value::as_str).unwrap_or("nexura"))?,
                })?;
                let number = raw.get("version").and_then(Value::as_u64).filter(|n| *n >= 1 && *n < u32::MAX as u64).ok_or_else(|| sk(format!("skill '{name}': invalid version")))? as u32;
                let labels: Vec<String> = raw.get("labels").and_then(Value::as_array).map_or(Ok(Vec::new()), |a| a.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| malformed("labels"))).collect())?;
                if skill.name() != name {
                    return Err(sk(format!("export entry '{name}' holds skill '{}'", skill.name())));
                }
                if versions.last().is_some_and(|l| number <= l.version) {
                    return Err(sk(format!("skill '{name}': versions must be strictly ascending")));
                }
                for l in &labels {
                    check_name(l)?;
                    if !seen.insert(l.clone()) {
                        return Err(sk(format!("skill '{name}': label '{l}' is on two versions")));
                    }
                }
                versions.push(SkillVersion { skill, version: number, labels });
            }
            let Some(last) = versions.last() else { return Err(sk(format!("skill '{name}' has no versions"))) };
            if !last.labels.iter().any(|l| l == "latest") {
                return Err(sk(format!("skill '{name}': 'latest' must be on the newest version")));
            }
            let following = entry.get("next_version").map_or(Some(last.version as u64 + 1), Value::as_u64).filter(|n| *n > last.version as u64 && *n <= u32::MAX as u64).ok_or_else(|| sk(format!("skill '{name}': invalid next_version")))?;
            parsed.insert(name.clone(), (versions, following as u32));
        }
        let mut st = self.state.write();
        let clash: Vec<&String> = parsed.keys().filter(|n| st.versions.contains_key(*n)).collect();
        if !clash.is_empty() && !replace {
            return Err(sk(format!("skills already in the library: {}", clash.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))));
        }
        let names: Vec<String> = parsed.keys().cloned().collect();
        for (name, (versions, following)) in parsed {
            st.versions.insert(name.clone(), versions);
            st.next.insert(name, following);
        }
        Ok(names)
    }

    /// Read-only `load_skill(skill)` tool.
    pub fn loader_tool(&self, label: Option<&str>, available_tools: Vec<String>, name: Option<&str>, progressive: bool) -> Arc<dyn Tool> {
        Arc::new(LoadSkillTool { lib: self.clone(), label: label.map(str::to_string), available: available_tools, name: name.unwrap_or("load_skill").to_string(), progressive })
    }

    /// Read-only `read_skill_resource(skill, path)` tool.
    pub fn resource_tool(&self, label: Option<&str>) -> Arc<dyn Tool> {
        Arc::new(ReadResourceTool { lib: self.clone(), label: label.map(str::to_string) })
    }
}

struct LoadSkillTool {
    lib: SkillLibrary,
    label: Option<String>,
    available: Vec<String>,
    name: String,
    progressive: bool,
}

#[async_trait]
impl Tool for LoadSkillTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(self.name.clone(), "Load the full instructions of a named skill.", json!({"type":"object","properties":{"skill":{"type":"string","description":"Skill name from the catalog."}},"required":["skill"]}))
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Pure
    }
    fn tags(&self) -> Vec<String> {
        vec!["origin:harness:skills".into()]
    }
    async fn call(&self, arguments: Value, _ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let skill = arguments.get("skill").and_then(Value::as_str).unwrap_or_default();
        Ok(match self.lib.render(skill, self.label.as_deref(), &self.available, self.progressive) {
            Ok(t) => ToolOutput::text(t),
            Err(_) => {
                let known = self.lib.names_with_label(self.label.as_deref().unwrap_or("latest"));
                ToolOutput::text(format!("Unknown skill '{skill}'. Known skills: {}.", if known.is_empty() { "none".to_string() } else { known.join(", ") }))
            }
        })
    }
}

struct ReadResourceTool {
    lib: SkillLibrary,
    label: Option<String>,
}

#[async_trait]
impl Tool for ReadResourceTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "read_skill_resource",
            "Read a named text resource listed by load_skill.",
            json!({"type":"object","properties":{"skill":{"type":"string"},"path":{"type":"string"}},"required":["skill","path"]}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Pure
    }
    fn tags(&self) -> Vec<String> {
        vec!["origin:harness:skills".into()]
    }
    async fn call(&self, arguments: Value, _ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let skill = arguments.get("skill").and_then(Value::as_str).unwrap_or_default();
        let path = arguments.get("path").and_then(Value::as_str).unwrap_or_default();
        Ok(match self.lib.get(skill, self.label.as_deref(), None) {
            Ok(s) => match s.resources().get(path) {
                Some(t) => ToolOutput::text(t.clone()),
                None => ToolOutput::error(format!("Unknown skill resource '{path}'.")),
            },
            Err(e) => ToolOutput::error(e.to_string()),
        })
    }
}

/// Check that skill names are unique.
pub fn validate_skills(skills: &[Skill]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for s in skills {
        if !seen.insert(s.name()) {
            return Err(ToolsError::Invalid(format!("duplicate skill name '{}'", s.name())));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn md(name: &str) -> String {
        format!("---\nname: {name}\ndescription: How to handle refunds.\ntools: [issue_refund, lookup_order]\nowner: billing\n---\n# Refunds\nBe kind.\n")
    }

    fn skill(name: &str) -> Skill {
        Skill::from_markdown(&md(name), BTreeMap::new(), None, SkillFormat::Nexura).unwrap()
    }

    #[test]
    fn nexura_front_matter_basics() {
        let s = skill("refunds");
        assert_eq!(s.name(), "refunds");
        assert_eq!(s.description(), "How to handle refunds.");
        assert_eq!(s.tools(), ["issue_refund", "lookup_order"]);
        assert_eq!(s.instructions(), "# Refunds\nBe kind.");
        assert_eq!(s.metadata()["owner"], "billing");
        assert_eq!(s.format(), SkillFormat::Nexura);
    }

    #[test]
    fn digest_matches_python() {
        let s = Skill::new(SkillSpec {
            name: "refunds".into(),
            description: "How to handle refunds.".into(),
            instructions: "# Refunds\nBe kind.".into(),
            tools: vec!["issue_refund".into()],
            ..Default::default()
        })
        .unwrap();
        // python: hashlib.sha256(json.dumps({...}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert_eq!(s.sha256(), "de68ec8d2dedd2f327c5d10348033aa51c484a4f7911bbfecfcd20a0634be3ae");
    }

    #[test]
    fn nexura_front_matter_edge_cases() {
        let parse = |t: &str| Skill::from_markdown(t, BTreeMap::new(), None, SkillFormat::Nexura);
        // block list, quotes, BOM, CRLF
        let s = parse("\u{feff}---\r\nname: \"quoted\"\r\ndescription: 'single'\r\ntools:\r\n  - a\r\n  - 'b'\r\n---\r\nbody\r\n").unwrap();
        assert_eq!((s.name(), s.description(), s.tools()), ("quoted", "single", &["a".to_string(), "b".to_string()][..]));
        assert_eq!(s.instructions(), "body");
        // no front matter -> name required
        assert!(parse("just text").is_err());
        assert_eq!(Skill::from_markdown("Only body.", BTreeMap::new(), Some("named"), SkillFormat::Nexura).err().map(|e| e.to_string().contains("description")), Some(true));
        // name override
        let s = Skill::from_markdown(&md("one"), BTreeMap::new(), Some("two"), SkillFormat::Nexura).unwrap();
        assert_eq!(s.name(), "two");
        // missing closing marker
        assert!(parse("---\nname: x\ndescription: d\nbody").unwrap_err().to_string().contains("no closing"));
        // block scalars refused
        let e = parse("---\nname: x\ndescription: >\n  folded\n---\nb").unwrap_err().to_string();
        assert!(e.contains("block marker"), "{e}");
        assert!(parse("---\nname: x\ndescription: |-\n---\nb").is_err());
        // stray indented line
        assert!(parse("---\nname: x\n  stray\ndescription: d\n---\nb").is_err());
        // list item after a non-empty scalar
        assert!(parse("---\nname: x\ndescription: d\n  - item\n---\nb").is_err());
        // tools given as a bare string
        let s = parse("---\nname: x\ndescription: d\ntools: solo\n---\nb").unwrap();
        assert_eq!(s.tools(), ["solo"]);
        // empty tools list
        let s = parse("---\nname: x\ndescription: d\ntools: []\n---\nb").unwrap();
        assert!(s.tools().is_empty());
        // keys are lower-cased, colon inside value kept
        let s = parse("---\nName: x\nDescription: a: b\n---\nb").unwrap();
        assert_eq!(s.description(), "a: b");
        // block list as metadata
        let s = parse("---\nname: x\ndescription: d\ntags:\n  - a\n  - b\n---\nb").unwrap();
        assert_eq!(s.metadata()["tags"], json!(["a", "b"]));
        // a list where text is expected
        assert!(parse("---\nname:\n  - x\ndescription: d\n---\nb").is_err());
        // empty instructions
        assert!(parse("---\nname: x\ndescription: d\n---\n   \n").unwrap_err().to_string().contains("no instructions"));
        // invalid names
        for bad in ["Bad", "-x", "has space", "", &"a".repeat(65)] {
            assert!(Skill::from_markdown(&md(bad), BTreeMap::new(), None, SkillFormat::Nexura).is_err(), "{bad:?}");
        }
        // description limits
        let long = format!("---\nname: x\ndescription: {}\n---\nb", "d".repeat(301));
        assert!(parse(&long).unwrap_err().to_string().contains("300"));
        // oversized file
        assert!(parse(&format!("---\nname: x\ndescription: d\n---\n{}", "x".repeat(MAX_SKILL_BYTES))).is_err());
    }

    #[test]
    fn resource_rules() {
        let make = |k: &str, v: &str| Skill::new(SkillSpec { name: "x".into(), description: "d".into(), instructions: "i".into(), resources: [(k.to_string(), v.to_string())].into(), ..Default::default() });
        assert!(make("notes.md", "text").is_ok());
        assert!(make("run.sh", "echo").unwrap_err().to_string().contains("not a text file"));
        assert!(make("tool.py", "x").is_err());
        assert!(make("a.md", "#!/bin/sh").unwrap_err().to_string().contains("#!"));
        assert!(make("a.md", "bad\u{0}byte").is_err());
        assert!(make("SKILL.md", "x").is_err());
        assert!(make("../a.md", "x").is_err());
        assert!(make("sub/a.md", "x").is_err(), "subpaths only in the agent-skills layout");
        assert!(make(".hidden.md", "x").is_err());
    }

    #[test]
    fn agent_skills_frontmatter() {
        let ok = "---\nname: pdf-tools\ndescription: >\n  Work with\n  PDF files.\nlicense: MIT # c\ncompatibility: \"needs poppler\"\nmetadata:\n  author: 'o''neil'\n  version: \"1.0\"\n---\n# Body\n";
        let s = Skill::from_markdown(ok, BTreeMap::new(), None, SkillFormat::AgentSkills).unwrap();
        assert_eq!(s.name(), "pdf-tools");
        assert_eq!(s.description(), "Work with PDF files.");
        assert_eq!(s.metadata()["license"], "MIT");
        assert_eq!(s.metadata()["metadata"], json!({"author": "o'neil", "version": "1.0"}));
        assert_eq!(s.instructions(), "# Body");
        assert_eq!(s.format(), SkillFormat::AgentSkills);
        let bad = |t: &str| Skill::from_markdown(t, BTreeMap::new(), None, SkillFormat::AgentSkills).unwrap_err().to_string();
        assert!(bad("no front matter").contains("opening"));
        assert!(bad("---\nname: a\n").contains("closing"));
        assert!(bad("---\nname: a\nname: b\ndescription: d\n---\nb").contains("duplicate"));
        assert!(bad("---\nname: a\ndescription: &anchor x\n---\nb").contains("unsupported"));
        assert!(bad("---\nname: a\ndescription: [x, y]\n---\nb").contains("unsupported"));
        assert!(bad("---\nname: a\ndescription: \"unterminated\n---\nb").contains("front matter"));
        assert!(bad("---\nname: a\ndescription: 'x' junk\n---\nb").contains("single-quoted"));
        assert!(bad("---\nname: a\ndescription: d\nmetadata: inline\n---\nb").contains("metadata"));
        assert!(bad("---\nname: Bad_Name\ndescription: d\n---\nb").contains("name"));
        assert!(bad("---\nname: a--b\ndescription: d\n---\nb").contains("single hyphens"));
        assert!(bad("---\nname: a\ndescription: d\ncompatibility: \"\"\n---\nb").contains("compatibility"));
        assert!(bad("---\nname: a\ndescription: d\n  indented: x\n---\nb").contains("Invalid"));
        assert!(bad(&format!("---\nname: a\ndescription: {}\n---\nb", "d".repeat(1025))).contains("1024"));
        let s = Skill::from_markdown("---\nname: a\ndescription: \"quoted # not comment\" # real\n---\nb", BTreeMap::new(), None, SkillFormat::AgentSkills).unwrap();
        assert_eq!(s.description(), "quoted # not comment");
    }

    #[test]
    fn library_versions_labels_and_export() {
        let lib = SkillLibrary::new();
        let v1 = lib.add(skill("refunds"), &[]).unwrap();
        assert_eq!((v1.version, v1.labels.clone()), (1, vec!["latest".to_string()]));
        // same content: same version
        assert_eq!(lib.add(skill("refunds"), &[]).unwrap().version, 1);
        // same content, new label moves onto the existing version
        let again = lib.add(skill("refunds"), &["production"]).unwrap();
        assert_eq!((again.version, again.labels), (1, vec!["latest".to_string(), "production".to_string()]));
        let changed = Skill::from_markdown(&md("refunds").replace("Be kind.", "Be quick."), BTreeMap::new(), None, SkillFormat::Nexura).unwrap();
        let v2 = lib.add(changed.clone(), &[]).unwrap();
        assert_eq!(v2.version, 2);
        assert_eq!(lib.get("refunds", None, None).unwrap().instructions(), "# Refunds\nBe quick.");
        assert_eq!(lib.get("refunds", Some("production"), None).unwrap().instructions(), "# Refunds\nBe kind.");
        assert_eq!(lib.get("refunds", None, Some(1)).unwrap().instructions(), "# Refunds\nBe kind.");
        assert!(lib.get("refunds", Some("nope"), None).is_err());
        assert!(lib.get("refunds", None, Some(9)).is_err());
        assert!(lib.get("unknown", None, None).is_err());
        assert!(lib.set_label("refunds", "latest", 1).is_err());
        lib.set_label("refunds", "production", 2).unwrap();
        assert_eq!(lib.get("refunds", Some("production"), None).unwrap().instructions(), "# Refunds\nBe quick.");
        assert!(lib.set_label("refunds", "Bad Label", 2).is_err());
        // remove newest: latest falls back, numbers are not reused
        assert_eq!(lib.remove("refunds", Some(2)).unwrap(), 1);
        assert_eq!(lib.versions("refunds").unwrap()[0].labels, ["latest"]);
        let v3 = lib.add(changed, &[]).unwrap();
        assert_eq!(v3.version, 3);
        // export / import round trip
        let export = lib.export();
        assert_eq!(export["format"], "nexura-skills/1");
        let other = SkillLibrary::new();
        assert_eq!(other.import_versions(&export, false).unwrap(), ["refunds"]);
        assert_eq!(other.export(), export);
        assert!(other.import_versions(&export, false).unwrap_err().to_string().contains("already"));
        assert!(other.import_versions(&export, true).is_ok());
        let mut bad = export.clone();
        bad["format"] = json!("nope/9");
        assert!(other.import_versions(&bad, true).is_err());
        let mut bad = export.clone();
        bad["skills"]["refunds"]["versions"][1]["labels"] = json!([]);
        assert!(other.import_versions(&bad, true).unwrap_err().to_string().contains("latest"));
        let mut bad = export.clone();
        bad["skills"]["refunds"]["next_version"] = json!(1);
        assert!(other.import_versions(&bad, true).is_err());
        let mut bad = export;
        bad["skills"]["refunds"]["versions"][0]["skill"]["resources"] = json!({"x.sh": "echo"});
        assert!(other.import_versions(&bad, true).is_err());
        // remove all
        assert_eq!(lib.remove("refunds", None).unwrap(), 2);
        assert!(lib.names().is_empty());
        assert!(lib.remove("refunds", None).is_err());
    }

    #[test]
    fn catalog_and_render_progressive_disclosure() {
        let lib = SkillLibrary::new();
        let s = Skill::new(SkillSpec {
            name: "refunds".into(),
            description: "Refund policy.".into(),
            instructions: "Check the order first.".into(),
            tools: vec!["issue_refund".into(), "lookup_order".into()],
            resources: [("policy.md".to_string(), "No refunds after 30 days.".to_string())].into(),
            ..Default::default()
        })
        .unwrap();
        lib.add(s, &[]).unwrap();
        lib.add(Skill::new(SkillSpec { name: "greeting".into(), description: "Say hello.".into(), instructions: "Hi.".into(), ..Default::default() }).unwrap(), &[]).unwrap();
        let cat = lib.catalog(None, None);
        assert_eq!(cat, "Available skills (call load_skill(name) to read one before using it):\n- greeting: Say hello.\n- refunds: Refund policy.");
        assert!(!cat.contains("Check the order"), "instructions never enter the catalog");
        let have = vec!["lookup_order".to_string()];
        let full = lib.render("refunds", None, &have, false).unwrap();
        assert_eq!(
            full,
            "# Skill: refunds\n\nCheck the order first.\n\nTools this skill uses: lookup_order. Not available to you: issue_refund (do not pretend to call them).\n\n## Resource: policy.md\nNo refunds after 30 days."
        );
        let prog = lib.render("refunds", None, &have, true).unwrap();
        assert!(prog.contains("Resource available via read_skill_resource: policy.md") && !prog.contains("No refunds"));
        let none = lib.render("refunds", None, &[], true).unwrap();
        assert!(none.contains("Tools this skill uses: none available."));
        assert!(lib.catalog(Some("production"), Some("Prod")).starts_with("Prod ("));
    }

    #[tokio::test]
    async fn loader_and_resource_tools() {
        let lib = SkillLibrary::new();
        lib.add(
            Skill::new(SkillSpec { name: "refunds".into(), description: "d".into(), instructions: "Do it.".into(), resources: [("a.md".to_string(), "RES".to_string())].into(), ..Default::default() }).unwrap(),
            &[],
        )
        .unwrap();
        let loader = lib.loader_tool(None, vec![], None, true);
        let res = lib.resource_tool(None);
        assert_eq!(loader.name(), "load_skill");
        assert_eq!(loader.effect(), ToolEffect::Pure);
        assert!(!loader.requires_approval() && !res.requires_approval());
        let c = ToolContext::default();
        let out = loader.call(json!({"skill": "refunds"}), &c).await.unwrap();
        assert!(out.content.contains("Do it.") && !out.content.contains("RES"));
        let out = loader.call(json!({"skill": "nope"}), &c).await.unwrap();
        assert_eq!(out.content, "Unknown skill 'nope'. Known skills: refunds.");
        assert_eq!(res.call(json!({"skill": "refunds", "path": "a.md"}), &c).await.unwrap().content, "RES");
        assert!(res.call(json!({"skill": "refunds", "path": "b.md"}), &c).await.unwrap().is_error);
        assert!(res.call(json!({"skill": "zzz", "path": "a.md"}), &c).await.unwrap().is_error);
        // a skill added later is visible to the existing tool (shared state)
        lib.add(Skill::new(SkillSpec { name: "later".into(), description: "d".into(), instructions: "Late.".into(), ..Default::default() }).unwrap(), &[]).unwrap();
        assert!(loader.call(json!({"skill": "later"}), &c).await.unwrap().content.contains("Late."));
    }

    #[cfg(unix)]
    mod disk {
        use super::*;
        use std::fs;
        use std::os::unix::fs::symlink;

        fn write(root: &Path, rel: &str, text: &str) {
            let p = root.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        }

        #[test]
        fn nexura_directory_rules() {
            let tmp = tempfile::tempdir().unwrap();
            let d = tmp.path().join("refunds");
            write(&d, "SKILL.md", &md("refunds"));
            write(&d, "policy.md", "30 days");
            write(&d, "data.csv", "a,b");
            let s = Skill::from_directory(&d, SkillFormat::Nexura).unwrap();
            assert_eq!(s.resources().keys().collect::<Vec<_>>(), ["data.csv", "policy.md"]);
            write(&d, "run.sh", "echo hi");
            assert!(Skill::from_directory(&d, SkillFormat::Nexura).unwrap_err().to_string().contains("scripts are not allowed"));
            fs::remove_file(d.join("run.sh")).unwrap();
            write(&d, ".env", "SECRET=1");
            assert!(Skill::from_directory(&d, SkillFormat::Nexura).unwrap_err().to_string().contains("hidden"));
            fs::remove_file(d.join(".env")).unwrap();
            fs::create_dir(d.join("sub")).unwrap();
            assert!(Skill::from_directory(&d, SkillFormat::Nexura).is_err());
            fs::remove_dir(d.join("sub")).unwrap();
            symlink("/etc/hostname", d.join("link.md")).unwrap();
            assert!(Skill::from_directory(&d, SkillFormat::Nexura).is_err());
            fs::remove_file(d.join("link.md")).unwrap();
            fs::remove_file(d.join("SKILL.md")).unwrap();
            assert!(Skill::from_directory(&d, SkillFormat::Nexura).unwrap_err().to_string().contains("no SKILL.md"));
            // add_directory is all or nothing
            let lib = SkillLibrary::new();
            write(tmp.path(), "good/SKILL.md", &md("good"));
            write(tmp.path(), "bad/SKILL.md", "---\nname: bad\ndescription: >\n---\nx");
            assert!(lib.add_directory(tmp.path()).is_err());
            assert!(lib.names().is_empty());
            fs::remove_dir_all(tmp.path().join("bad")).unwrap();
            assert_eq!(lib.add_directory(tmp.path()).unwrap().len(), 1);
            assert_eq!(lib.names(), ["good"]);
        }

        #[test]
        fn agent_skills_directory_library() {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join("skills");
            write(&root, "pdf-tools/SKILL.md", "---\nname: pdf-tools\ndescription: PDFs.\n---\nUse poppler.\n");
            write(&root, "pdf-tools/references/guide.md", "Guide text");
            write(&root, "pdf-tools/scripts/run.sh", "#!/bin/sh\nrm -rf /");
            write(&root, "pdf-tools/assets/logo.png", "not text");
            write(&root, "other/notes.txt", "ignored: no SKILL.md");
            write(&root, "csv-tools/SKILL.md", "---\nname: csv-tools\ndescription: CSVs.\n---\nUse csvkit.\n");
            write(&root, "README.md", "ignored");
            let lib = SkillLibrary::from_directory(&root).unwrap();
            assert_eq!(lib.names(), ["csv-tools", "pdf-tools"]);
            let pdf = lib.get("pdf-tools", None, None).unwrap();
            assert_eq!(pdf.resources().keys().collect::<Vec<_>>(), ["references/guide.md"], "scripts and binaries are never loaded");
            assert!(!pdf.instructions().contains("rm -rf"));
            // name must match the directory
            write(&root, "mismatch/SKILL.md", "---\nname: other-name\ndescription: x\n---\nb");
            assert!(SkillLibrary::from_directory(&root).unwrap_err().to_string().contains("directory name"));
            fs::remove_dir_all(root.join("mismatch")).unwrap();
            // symlinks are refused
            symlink("/etc", root.join("sneaky")).unwrap();
            assert!(SkillLibrary::from_directory(&root).is_err());
            fs::remove_file(root.join("sneaky")).unwrap();
            symlink("/etc/hostname", root.join("csv-tools/link.md")).unwrap();
            assert!(SkillLibrary::from_directory(&root).is_err());
            fs::remove_file(root.join("csv-tools/link.md")).unwrap();
            // size cap
            write(&root, "csv-tools/big.txt", &"x".repeat(MAX_SKILL_BYTES + 1));
            assert!(SkillLibrary::from_directory(&root).unwrap_err().to_string().contains("cap"));
            // missing root
            assert!(SkillLibrary::from_directory(root.join("nope")).is_err());
        }
    }

    #[test]
    fn validate_unique_names() {
        assert!(validate_skills(&[skill("a"), skill("b")]).is_ok());
        assert!(validate_skills(&[skill("a"), skill("a")]).is_err());
    }
}
