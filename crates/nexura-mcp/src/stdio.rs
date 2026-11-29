//! Spawn an MCP server as a child process and talk newline-delimited JSON over its pipes.
//!
//! Safety defaults mirror the Python SDK: only launchers in an allowlist may run (default
//! `python, python3, uv, uvx, node, npx`; a path is accepted only when it resolves to the same file as the
//! bare name on `PATH`), command-line code flags (`python -c`, `node -e`, ...) are refused under the default
//! list, and environment variables that change what a launcher loads (`PATH`, `LD_*`, `PYTHON*`, `NODE_*`, ...)
//! are refused unless allowed explicitly. Stderr is drained into a bounded tail so a chatty server never blocks.
//! Shutdown follows <https://modelcontextprotocol.io/specification/2025-03-26/basic/lifecycle#shutdown>: close
//! stdin, wait a grace period, then kill.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::Value;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};

use crate::error::{McpError, McpResult};
use crate::transport::{Inbound, McpTransport, StreamTransport, DEFAULT_MAX_LINE_BYTES};

/// Launchers allowed by default.
pub const DEFAULT_ALLOWED_COMMANDS: [&str; 6] = ["python", "python3", "uv", "uvx", "node", "npx"];
/// Environment keys that are fine even though they match a blocked prefix.
pub const SAFE_ENV_KEYS: [&str; 7] =
    ["PYTHONUNBUFFERED", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8", "PYTHONHASHSEED", "NODE_ENV", "NODE_NO_WARNINGS"];
const CODE_LOADING_ENV_KEYS: [&str; 17] = [
    "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "GCONV_PATH", "BASH_ENV", "ENV", "SHELL", "COMSPEC", "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
];
const CODE_LOADING_ENV_PREFIXES: [&str; 18] = [
    "LD_", "DYLD_", "PYTHON", "NODE_", "NPM_CONFIG_", "YARN_", "PNPM_", "UV_", "PIP_", "XDG_", "PERL", "RUBY", "GEM_", "BUNDLE_", "CONDA",
    "VIRTUAL_ENV", "DENO_", "BUN_",
];
const STDERR_TAIL_BYTES: usize = 8192;

/// How to launch the server.
#[derive(Clone)]
pub struct StdioConfig {
    /// Executable.
    pub command: String,
    /// Arguments.
    pub args: Vec<String>,
    /// Extra environment (merged over this process's).
    pub env: BTreeMap<String, String>,
    /// Working directory.
    pub cwd: Option<PathBuf>,
    /// Launcher allowlist; `None` allows any executable (explicit opt-in, see [`StdioConfig::allow_any_command`]).
    pub allowed_commands: Option<Vec<String>>,
    /// Skip the command-line-code and code-loading-env checks.
    pub allow_inline_code: bool,
    /// Largest accepted line from the server.
    pub max_line_bytes: usize,
    /// How long to wait for a clean exit after closing stdin before killing the process.
    pub shutdown_grace: Duration,
    default_list: bool,
}

impl StdioConfig {
    /// Launch `command` under the default allowlist.
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            allowed_commands: Some(DEFAULT_ALLOWED_COMMANDS.iter().map(|s| s.to_string()).collect()),
            allow_inline_code: false,
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
            shutdown_grace: Duration::from_secs(2),
            default_list: true,
        }
    }

    /// Set the arguments.
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    /// Add an environment variable.
    pub fn env(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.env.insert(k.into(), v.into());
        self
    }

    /// Set the working directory.
    pub fn cwd(mut self, p: impl Into<PathBuf>) -> Self {
        self.cwd = Some(p.into());
        self
    }

    /// Replace the allowlist with your own launchers (inline-code checks no longer apply).
    pub fn allow_commands<I, S>(mut self, cmds: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_commands = Some(cmds.into_iter().map(Into::into).collect());
        self.default_list = false;
        self
    }

    /// Allow any executable. Only use this with commands you control.
    pub fn allow_any_command(mut self) -> Self {
        self.allowed_commands = None;
        self.default_list = false;
        self
    }

    /// Allow command-line code flags and code-loading environment variables.
    pub fn allow_inline_code(mut self, yes: bool) -> Self {
        self.allow_inline_code = yes;
        self
    }

    /// Check the allowlist, inline-code and environment rules without spawning.
    pub fn validate(&self) -> McpResult<()> {
        if self.command.is_empty() {
            return Err(McpError::Config("Subprocess command cannot be empty.".into()));
        }
        if let Some(allowed) = &self.allowed_commands {
            let base = Path::new(&self.command).file_name().and_then(|s| s.to_str()).unwrap_or("");
            let explicit = allowed.iter().any(|a| a == &self.command);
            let by_name = allowed.iter().any(|a| a == base) && is_trusted_launcher(&self.command);
            if !explicit && !by_name {
                return Err(McpError::CommandNotAllowed(format!("'{}' is not in the allowlisted stdio executables: {allowed:?}.", self.command)));
            }
        }
        if !self.allow_inline_code {
            if self.default_list {
                let mut full = vec![self.command.clone()];
                full.extend(self.args.iter().cloned());
                if let Some(bad) = inline_code_argument(&full) {
                    return Err(McpError::CommandNotAllowed(format!("{} {bad}", self.command)));
                }
            }
            if let Some(bad) = code_loading_env_key(&self.env) {
                return Err(McpError::CommandNotAllowed(format!("{} {bad}", self.command)));
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for StdioConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioConfig")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env_keys", &self.env.keys().collect::<Vec<_>>())
            .field("cwd", &self.cwd)
            .finish()
    }
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

/// A bare name, or a path resolving to the same file `PATH` gives for that name.
fn is_trusted_launcher(command: &str) -> bool {
    if !command.contains('/') && !command.contains('\\') {
        return true;
    }
    let Ok(target) = std::fs::canonicalize(command) else { return false };
    let base = Path::new(command).file_name().and_then(|s| s.to_str()).unwrap_or("");
    find_on_path(base).and_then(|p| std::fs::canonicalize(p).ok()).is_some_and(|p| p == target)
}

fn is_python(name: &str) -> bool {
    let n = name.strip_suffix(".exe").unwrap_or(name);
    n.strip_prefix("python").is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

fn is_node(name: &str) -> bool {
    name == "node" || name == "node.exe"
}

fn python_inline(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        i += 1;
        if arg == "-" {
            return Some(arg.clone());
        }
        if let Some(long) = arg.strip_prefix("--") {
            if matches!(long.split('=').next().unwrap_or(""), "command" | "exec" | "eval") {
                return Some(arg.clone());
            }
            continue;
        }
        if !arg.starts_with('-') {
            return None;
        }
        let chars: Vec<char> = arg.chars().skip(1).collect();
        for (pos, ch) in chars.iter().enumerate() {
            match ch {
                'c' | 'i' => return Some(arg.clone()),
                'm' => return None,
                'W' | 'X' => {
                    if pos == chars.len() - 1 {
                        i += 1;
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    Some("(no script: program read from stdin)".into())
}

fn node_inline(args: &[String]) -> Option<String> {
    for arg in args {
        if arg == "-" {
            return Some(arg.clone());
        }
        if !arg.starts_with('-') {
            return None;
        }
        if let Some(long) = arg.strip_prefix("--") {
            let name = long.split('=').next().unwrap_or("");
            if ["eval", "print", "require", "import", "loader", "experimental-loader", "interactive"].contains(&name) {
                return Some(arg.clone());
            }
            continue;
        }
        if arg.chars().skip(1).any(|c| matches!(c, 'e' | 'p' | 'r' | 'i')) {
            return Some(arg.clone());
        }
    }
    Some("(no script: program read from stdin)".into())
}

/// The argument that makes a launcher run command-line code, if any.
pub(crate) fn inline_code_argument(command: &[String]) -> Option<String> {
    let base = Path::new(&command[0]).file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let args = &command[1..];
    if matches!(base.as_str(), "uv" | "uvx" | "uv.exe") {
        for (i, a) in args.iter().enumerate() {
            let n = Path::new(a).file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if is_python(&n) || is_node(&n) {
                let mut rest = vec![a.clone()];
                rest.extend(args[i + 1..].iter().cloned());
                return inline_code_argument(&rest);
            }
        }
        return None;
    }
    if is_python(&base) {
        return python_inline(args);
    }
    if is_node(&base) {
        return node_inline(args);
    }
    if base == "npx" || base == "npx.cmd" {
        for a in args {
            if !a.starts_with('-') {
                return None;
            }
            if a.split('=').next() == Some("--call") || a.starts_with("-c") {
                return Some(a.clone());
            }
        }
    }
    None
}

/// The first caller-supplied variable that could change what the launcher runs.
pub(crate) fn code_loading_env_key(env: &BTreeMap<String, String>) -> Option<String> {
    for key in env.keys() {
        let upper = key.to_ascii_uppercase();
        if SAFE_ENV_KEYS.contains(&upper.as_str()) {
            continue;
        }
        if CODE_LOADING_ENV_KEYS.contains(&upper.as_str()) || CODE_LOADING_ENV_PREFIXES.iter().any(|p| upper.starts_with(p)) {
            return Some(format!("env {key}"));
        }
    }
    None
}

/// A running child process speaking MCP over stdio.
pub struct StdioTransport {
    io: StreamTransport,
    child: tokio::sync::Mutex<Option<Child>>,
    stderr_tail: Arc<Mutex<Vec<u8>>>,
    stderr_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    grace: Duration,
}

impl StdioTransport {
    /// Validate `config` and spawn the child. The process is killed if the transport is dropped.
    pub fn spawn(config: &StdioConfig) -> McpResult<Self> {
        config.validate()?;
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args).envs(&config.env).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        if let Some(cwd) = &config.cwd {
            cmd.current_dir(cwd);
        }
        let mut child = cmd.spawn().map_err(|e| McpError::Transport(format!("failed to start '{}': {}", config.command, e.kind())))?;
        let stdin = child.stdin.take().ok_or_else(|| McpError::Transport("child has no stdin".into()))?;
        let stdout = child.stdout.take().ok_or_else(|| McpError::Transport("child has no stdout".into()))?;
        let mut stderr = child.stderr.take().ok_or_else(|| McpError::Transport("child has no stderr".into()))?;
        let tail: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
        let t = tail.clone();
        let task = tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                let mut g = t.lock();
                g.extend_from_slice(&buf[..n]);
                let excess = g.len().saturating_sub(STDERR_TAIL_BYTES);
                g.drain(..excess);
            }
        });
        Ok(Self {
            io: StreamTransport::new(stdout, stdin, config.max_line_bytes),
            child: tokio::sync::Mutex::new(Some(child)),
            stderr_tail: tail,
            stderr_task: Mutex::new(Some(task)),
            grace: config.shutdown_grace,
        })
    }

    /// The last 8 KiB the server wrote to stderr.
    pub fn stderr_tail(&self) -> String {
        String::from_utf8_lossy(&self.stderr_tail.lock()).into_owned()
    }
}

#[async_trait]
impl McpTransport for StdioTransport {
    async fn send(&self, message: Value) -> McpResult<()> {
        self.io.send(message).await
    }

    async fn recv(&self) -> McpResult<Option<Inbound>> {
        self.io.recv().await
    }

    async fn close(&self) -> McpResult<()> {
        self.io.close().await?; // closes the child's stdin
        if let Some(mut child) = self.child.lock().await.take() {
            if tokio::time::timeout(self.grace, child.wait()).await.is_err() {
                let _ = child.start_kill();
                let _ = child.wait().await;
            }
        }
        if let Some(t) = self.stderr_task.lock().take() {
            t.abort();
        }
        Ok(())
    }

    fn diagnostics(&self) -> Option<String> {
        Some(self.stderr_tail())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn default_allowlist_refuses_other_launchers() {
        assert!(StdioConfig::new("python3").args(["server.py"]).validate().is_ok());
        assert!(StdioConfig::new("npx").args(["-y", "pkg"]).validate().is_ok());
        let e = StdioConfig::new("bash").args(["-c", "echo"]).validate().unwrap_err();
        assert!(matches!(e, McpError::CommandNotAllowed(_)));
        assert!(StdioConfig::new("bash").allow_commands(["bash"]).validate().is_ok());
        assert!(StdioConfig::new("anything").allow_any_command().validate().is_ok());
        assert!(StdioConfig::new("").validate().is_err());
    }

    #[test]
    fn path_must_resolve_to_trusted_launcher() {
        let e = StdioConfig::new("/tmp/evil/python3").validate().unwrap_err();
        assert!(matches!(e, McpError::CommandNotAllowed(_)));
        // listed verbatim is the operator's explicit choice
        assert!(StdioConfig::new("/tmp/evil/python3").allow_commands(["/tmp/evil/python3"]).validate().is_ok());
    }

    #[test]
    fn inline_code_flags_refused_under_default_list() {
        for args in [&["-c", "print(1)"][..], &["-"], &[], &["-i", "x.py"], &["-W", "ignore", "-c", "1"]] {
            assert!(StdioConfig::new("python3").args(args.iter().copied()).validate().is_err(), "{args:?}");
        }
        assert!(StdioConfig::new("python3").args(["-m", "server", "-c", "cfg"]).validate().is_ok());
        assert!(StdioConfig::new("python3").args(["-u", "server.py", "-c", "cfg"]).validate().is_ok());
        assert!(StdioConfig::new("python3").args(["-c", "1"]).allow_inline_code(true).validate().is_ok());
        assert!(StdioConfig::new("node").args(["-e", "1"]).validate().is_err());
        assert!(StdioConfig::new("node").args(["--require", "x", "s.js"]).validate().is_err());
        assert!(StdioConfig::new("node").args(["s.js", "-e"]).validate().is_ok());
        assert!(StdioConfig::new("npx").args(["-c", "sh"]).validate().is_err());
        assert!(StdioConfig::new("uv").args(["run", "python3", "-c", "1"]).validate().is_err());
        assert!(StdioConfig::new("uvx").args(["tool"]).validate().is_ok());
        assert_eq!(inline_code_argument(&s(&["python3.12", "--command=x"])), Some("--command=x".into()));
    }

    #[test]
    fn code_loading_env_refused() {
        for k in ["PATH", "ld_preload", "PYTHONPATH", "NODE_OPTIONS", "UV_INDEX_URL", "HOME"] {
            assert!(StdioConfig::new("python3").args(["s.py"]).env(k, "x").validate().is_err(), "{k}");
        }
        assert!(StdioConfig::new("python3").args(["s.py"]).env("PYTHONUNBUFFERED", "1").env("API_REGION", "eu").validate().is_ok());
        // applies under custom allowlists too
        assert!(StdioConfig::new("cat").allow_any_command().env("LD_PRELOAD", "x").validate().is_err());
        assert!(StdioConfig::new("cat").allow_any_command().env("LD_PRELOAD", "x").allow_inline_code(true).validate().is_ok());
    }

    #[test]
    fn debug_hides_env_values() {
        let c = StdioConfig::new("python3").env("API_TOKEN", "sekrit-value");
        let d = format!("{c:?}");
        assert!(d.contains("API_TOKEN") && !d.contains("sekrit-value"));
    }

    /// Spawns `cat`, which echoes each line back: checks framing over real pipes and shutdown.
    #[tokio::test]
    #[ignore = "spawns /bin/cat"]
    async fn cat_echoes_frames_and_shuts_down() {
        let t = StdioTransport::spawn(&StdioConfig::new("cat").allow_commands(["cat"])).unwrap();
        t.send(json!({"jsonrpc":"2.0","method":"echo","params":{"a":"x\ny"}})).await.unwrap();
        assert_eq!(t.recv().await.unwrap(), Some(Inbound::Message(json!({"jsonrpc":"2.0","method":"echo","params":{"a":"x\ny"}}))));
        t.close().await.unwrap();
        assert_eq!(t.recv().await.unwrap(), None);
    }
}
