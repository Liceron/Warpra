//! Builder (spec 10.2), persistence wiring (10.4 / 12.1), startup order (13.1) and graceful shutdown (13.4).

use std::future::Future;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use indexmap::IndexMap;
use warpra::{BaseStore, CheckpointSaver, GraphError, InMemorySaver, InMemoryStore, IndexConfig, Pregel, TTLConfig};
use nexura_llm::{ModelRegistry, ProviderOptions};
use serde_json::Value;
use sqlx::postgres::PgPoolOptions;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};

use crate::auth::DenyList;
use crate::config::{process_env, ConfigError, EnvLookup, FileConfig, MigrateMode, Settings, IGNORED_CLI_VARS};
use crate::db::{migrations, BackendKind, DbError, MemoryMetaStore, MetaStore, PostgresMetaStore, SqliteMetaStore};
use crate::queue::NoRuns;
use crate::registry::{build_registry, GraphContext, GraphFactory, GraphSchemas, GraphSpec, ToolSources};
use crate::state::{AppInner, AppState, BackendHandles, Lifecycle};
use crate::wire::WireMessages;
use crate::state::RunComponents;

/// Startup failure.
#[derive(Debug, thiserror::Error)]
pub enum StartupError {
    /// Invalid configuration (exit code 2).
    #[error("configuration error: {0}")]
    Config(#[from] ConfigError),
    /// Database / migration failure.
    #[error("database error: {0}")]
    Db(#[from] DbError),
    /// Bind / IO failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl StartupError {
    /// Process exit code (2 for configuration errors, 1 otherwise).
    pub fn exit_code(&self) -> i32 {
        match self {
            StartupError::Config(_) => 2,
            _ => 1,
        }
    }
}

fn storage(e: impl std::fmt::Display) -> DbError {
    DbError::Other(e.to_string())
}

/// Builder of a [`Server`] (spec 10.2).
pub struct ServerBuilder {
    config_path: Option<PathBuf>,
    config_value: Option<Value>,
    code: IndexMap<String, GraphSpec>,
    models: Option<Arc<ModelRegistry>>,
    env: EnvLookup,
    components: Option<RunComponentsFactory>,
}

/// Builds the run machinery once the database is connected: receives the backend handles (pools /
/// memory tables), the settings, the config file and the environment (webhook header templates).
/// The default is [`crate::runs::default_components`].
pub type RunComponentsFactory = Arc<dyn Fn(&BackendHandles, &Settings, &FileConfig, &EnvLookup) -> Result<RunComponents, ConfigError> + Send + Sync>;

impl Default for ServerBuilder {
    fn default() -> Self {
        ServerBuilder {
            config_path: None,
            config_value: None,
            code: IndexMap::new(),
            models: None,
            env: process_env(),
            components: Some(crate::runs::default_components()),
        }
    }
}

impl ServerBuilder {
    /// Use this config file (default: `WARPRA_CONFIG`, else `./warpra.json` when present).
    pub fn config_file(mut self, path: impl Into<PathBuf>) -> Result<Self, ConfigError> {
        let p = path.into();
        if !p.is_file() {
            return Err(ConfigError(format!("config file {} not found", p.display())));
        }
        self.config_path = Some(p);
        Ok(self)
    }

    /// Use an in-memory config document (same rules as the file; relative paths resolve against the
    /// working directory).
    pub fn config_json(mut self, v: Value) -> Self {
        self.config_value = Some(v);
        self
    }

    /// Environment lookup (default: the process environment).
    pub fn env(mut self, env: EnvLookup) -> Self {
        // injected lookups get the same pre-rename `NEXURA_LGS_*` fallback as the process environment
        self.env = crate::config::with_legacy_names(env);
        self
    }

    /// Register a graph factory (spec 10.2). The factory receives the server's checkpointer and store in
    /// [`GraphContext`] and must compile the graph with them.
    pub fn graph<F, Fut>(mut self, graph_id: impl Into<String>, factory: F) -> Self
    where
        F: Fn(GraphContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Pregel, GraphError>> + Send + 'static,
    {
        let f: Arc<dyn GraphFactory> = Arc::new(factory);
        self.code.insert(graph_id.into(), GraphSpec::new(f));
        self
    }

    fn spec_mut(&mut self, graph_id: &str) -> Option<&mut GraphSpec> {
        let s = self.code.get_mut(graph_id);
        if s.is_none() {
            tracing::warn!(graph = graph_id, "graph option set for a graph that is not registered (call .graph() first)");
        }
        s
    }

    /// Description of the graph's default assistant.
    pub fn graph_description(mut self, graph_id: &str, description: impl Into<String>) -> Self {
        if let Some(s) = self.spec_mut(graph_id) {
            s.description = Some(description.into());
        }
        self
    }

    /// JSON Schemas served by `/assistants/{id}/schemas`.
    pub fn schemas(mut self, graph_id: &str, schemas: GraphSchemas) -> Self {
        if let Some(s) = self.spec_mut(graph_id) {
            s.schemas = Some(schemas);
        }
        self
    }

    /// State keys holding message lists (default `["messages"]`).
    pub fn message_keys<I, S>(mut self, graph_id: &str, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Some(s) = self.spec_mut(graph_id) {
            s.message_keys = keys.into_iter().map(Into::into).collect();
        }
        self
    }

    /// Message wire shape (default LangChain).
    pub fn wire_messages(mut self, graph_id: &str, mode: WireMessages) -> Self {
        if let Some(s) = self.spec_mut(graph_id) {
            s.wire = mode;
        }
        self
    }

    /// Model registry for declarative agents (default: the offline `fake` provider plus, with the
    /// `providers` feature, every real provider reading credentials from the environment).
    pub fn model_registry(mut self, registry: Arc<ModelRegistry>) -> Self {
        self.models = Some(registry);
        self
    }

    /// Replace the run machinery (run store, broker, worker pool, cron store, webhooks, hooks), built
    /// after the database connection. The default is [`crate::runs::default_components`].
    pub fn run_components(mut self, factory: RunComponentsFactory) -> Self {
        self.components = Some(factory);
        self
    }

    /// Run without run machinery: the run and cron routes answer 501 and [`NoRuns`] is used.
    pub fn without_run_components(mut self) -> Self {
        self.components = None;
        self
    }

    /// Load and validate the configuration.
    pub fn build(self) -> Result<Server, ConfigError> {
        let pre = Settings::from_env(&self.env, None)?;
        let file = if let Some(v) = self.config_value {
            FileConfig::from_value(v, &std::env::current_dir().unwrap_or_default(), &self.env)?
        } else {
            let explicit = self.config_path.clone().or_else(|| (self.env)("WARPRA_CONFIG").map(PathBuf::from));
            match explicit {
                Some(p) => FileConfig::load(&p, &self.env)?,
                None if pre.config_path.is_file() => FileConfig::load(&pre.config_path, &self.env)?,
                None => FileConfig::default(),
            }
        };
        let settings = Settings::from_env(&self.env, Some(&file))?;
        settings.validate_auth()?;
        if let Some(p) = &file.http.mount_prefix {
            if !p.starts_with('/') || p.ends_with('/') || p.len() < 2 {
                return Err(ConfigError("http.mount_prefix must start with '/' and not end with '/' (e.g. \"/api\")".into()));
            }
        }
        crate::auth::cors_layer(file.http.cors.as_ref())?;
        for v in IGNORED_CLI_VARS {
            if (self.env)(v).is_some() {
                tracing::warn!(variable = v, "unsupported variable is set and ignored by warpra-server");
            }
        }
        if !file.auth.configurable_allow.is_empty() {
            tracing::warn!(keys = ?file.auth.configurable_allow, "configurable deny-list exemptions (auth.configurable_allow)");
        }
        let models = self.models.unwrap_or_else(|| Arc::new(default_model_registry(&self.env)));
        Ok(Server { file, settings, code: self.code, models, env: self.env, components: self.components })
    }
}

/// `ModelRegistry::with_builtins()` plus every compiled-in provider (feature `providers`).
pub fn default_model_registry(env: &EnvLookup) -> ModelRegistry {
    let reg = ModelRegistry::with_builtins();
    #[cfg(feature = "providers")]
    {
        let e = env.clone();
        crate::providers::register_providers_with_env(&reg, Arc::new(move |k: &str| e(k)));
    }
    #[cfg(not(feature = "providers"))]
    let _ = env;
    reg
}

/// A configured server (not yet connected).
pub struct Server {
    file: FileConfig,
    settings: Settings,
    code: IndexMap<String, GraphSpec>,
    models: Arc<ModelRegistry>,
    env: EnvLookup,
    components: Option<RunComponentsFactory>,
}

/// A started application: the router plus its state and background tasks.
pub struct App {
    /// The HTTP router (drive it with `tower::ServiceExt::oneshot` in tests).
    pub router: Router,
    /// Shared state.
    pub state: AppState,
    background: Vec<tokio::task::JoinHandle<()>>,
    _lock: Option<std::fs::File>,
}

impl App {
    /// Stop background tasks, abort and requeue in-flight runs, close tool connections and pools.
    pub async fn shutdown(self) {
        self.state.lifecycle.begin_shutdown();
        if let Some(pool) = &self.state.worker_pool {
            pool.drain(Duration::ZERO).await;
        }
        for h in &self.background {
            h.abort();
        }
        self.state.tools.close().await;
        match &self.state.handles {
            BackendHandles::Sqlite(p) => p.close().await,
            BackendHandles::Postgres(p) => p.close().await,
            BackendHandles::Memory(_) => {}
        }
    }
}

struct Persistence {
    meta: Arc<dyn MetaStore>,
    saver: Arc<dyn CheckpointSaver>,
    store: Arc<dyn BaseStore>,
    kind: BackendKind,
    handles: BackendHandles,
    lock: Option<std::fs::File>,
}

/// Which backend a URL / config selects (spec 10.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendChoice {
    /// In-process.
    Memory,
    /// SQLite connection string (`sqlite:...`).
    Sqlite(String),
    /// Postgres URL.
    Postgres(String),
}

/// Resolve the backend: env URL first (`postgres://` / `postgresql://` / `sqlite:`), then
/// `checkpointer.backend`, else memory.
pub fn backend_choice(settings: &Settings, file: &FileConfig) -> Result<BackendChoice, ConfigError> {
    if let Some(u) = &settings.database_url {
        return if u.starts_with("postgres://") || u.starts_with("postgresql://") {
            Ok(BackendChoice::Postgres(u.clone()))
        } else if u.starts_with("sqlite:") {
            Ok(BackendChoice::Sqlite(u.clone()))
        } else {
            Err(ConfigError("database URL must start with postgres://, postgresql:// or sqlite:".into()))
        };
    }
    let c = &file.checkpointer;
    match c.backend.as_deref() {
        Some("postgres") => c.uri.clone().map(BackendChoice::Postgres).ok_or_else(|| ConfigError("checkpointer.backend postgres needs checkpointer.uri or DATABASE_URI".into())),
        Some("sqlite") => {
            if let Some(u) = &c.uri {
                return Ok(BackendChoice::Sqlite(u.clone()));
            }
            let p = c.path.clone().ok_or_else(|| ConfigError("checkpointer.backend sqlite needs checkpointer.path".into()))?;
            Ok(BackendChoice::Sqlite(format!("sqlite:{}", file.base_dir.join(p).display())))
        }
        Some("memory") | None => Ok(BackendChoice::Memory),
        Some(other) => Err(ConfigError(format!("checkpointer.backend must be postgres, sqlite or memory, got {other}"))),
    }
}

fn store_ttl(file: &FileConfig) -> Option<TTLConfig> {
    file.store.ttl.as_ref().map(|t| TTLConfig { default_ttl: t.default_ttl, refresh_on_read: t.refresh_on_read, sweep_interval_minutes: t.sweep_interval_minutes, omit_expired: true })
}

fn store_index(file: &FileConfig, models: &ModelRegistry) -> Result<Option<(IndexConfig, usize)>, ConfigError> {
    let Some(ix) = &file.store.index else { return Ok(None) };
    let mut opts = ProviderOptions::new();
    opts.extra.insert("dimensions".into(), Value::from(ix.dims));
    let embedder = models.init_embedding_model(&ix.embed, &opts).map_err(|e| ConfigError(format!("store.index.embed: {e}")))?;
    let fields = ix.fields.clone().unwrap_or_else(|| vec!["$".into()]);
    Ok(Some((IndexConfig::new(embedder).with_fields(fields), ix.dims)))
}

fn sqlite_lock(url: &str) -> Result<Option<std::fs::File>, StartupError> {
    let path = url.trim_start_matches("sqlite://").trim_start_matches("sqlite:");
    let path = path.split('?').next().unwrap_or(path);
    if path.is_empty() || path.contains(":memory:") || url.contains("mode=memory") {
        return Ok(None);
    }
    let lock_path = format!("{path}.lock");
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: flock on a file descriptor we own; non-blocking.
        let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(StartupError::Config(ConfigError(format!("SQLite database {path} is in use by another warpra-server process ({lock_path} is locked); SQLite supports a single replica"))));
        }
    }
    Ok(Some(f))
}

async fn connect(settings: &Settings, file: &FileConfig, models: &ModelRegistry, migrate_only: bool) -> Result<Persistence, StartupError> {
    let index = store_index(file, models)?;
    let ttl = store_ttl(file);
    match backend_choice(settings, file)? {
        BackendChoice::Memory => {
            if !migrate_only {
                tracing::warn!("no database configured: using the in-memory backend (data is lost on exit)");
            }
            let meta = Arc::new(MemoryMetaStore::new());
            let mut store = match index {
                Some((ix, _)) => InMemoryStore::with_index(ix),
                None => InMemoryStore::new(),
            };
            if let Some(t) = ttl {
                store = store.with_ttl(t);
            }
            Ok(Persistence { meta: meta.clone(), saver: Arc::new(InMemorySaver::new()), store: Arc::new(store), kind: BackendKind::Memory, handles: BackendHandles::Memory(meta), lock: None })
        }
        BackendChoice::Sqlite(url) => {
            let lock = sqlite_lock(&url)?;
            let memory = url.contains(":memory:") || url.contains("mode=memory");
            let opts = SqliteConnectOptions::from_str(&url)
                .map_err(storage)?
                .create_if_missing(true)
                .journal_mode(if memory { SqliteJournalMode::Memory } else { SqliteJournalMode::Wal })
                .busy_timeout(Duration::from_secs(10))
                .foreign_keys(true);
            let mut po = SqlitePoolOptions::new().max_connections(if memory { 1 } else { 8 });
            if memory {
                po = po.min_connections(1).idle_timeout(None).max_lifetime(None);
            }
            let pool = po.connect_with(opts).await.map_err(DbError::from)?;
            match settings.migrate {
                MigrateMode::Auto => {
                    migrations::migrate_sqlite(&pool).await?;
                }
                MigrateMode::Skip => {
                    let pending = migrations::pending_sqlite(&pool).await?;
                    if !pending.is_empty() {
                        return Err(DbError::Migration(format!("pending migrations {pending:?} and WARPRA_MIGRATE=skip")).into());
                    }
                }
            }
            let saver = warpra_checkpoint_sqlite::SqliteSaver::from_pool(pool.clone());
            saver.setup().await.map_err(storage)?;
            let mut store = warpra_checkpoint_sqlite::SqliteStore::from_pool(pool.clone()).await.map_err(storage)?;
            if let Some((ix, _)) = index {
                store = store.with_index(ix);
            }
            if let Some(t) = ttl {
                store = store.with_ttl(t);
            }
            Ok(Persistence {
                meta: Arc::new(SqliteMetaStore::new(pool.clone())),
                saver: Arc::new(saver),
                store: Arc::new(store),
                kind: BackendKind::Sqlite,
                handles: BackendHandles::Sqlite(pool),
                lock,
            })
        }
        BackendChoice::Postgres(url) => {
            let pool = PgPoolOptions::new()
                .max_connections((settings.n_jobs_per_worker + 10) as u32)
                .acquire_timeout(Duration::from_secs(10))
                .connect(&url)
                .await
                .map_err(|e| {
                    let pw = url::Url::parse(&url).ok().and_then(|u| u.password().map(String::from)).unwrap_or_default();
                    DbError::Unavailable(format!("cannot connect to Postgres: {}", nexura_core::http::safe_error_snippet(&e.to_string(), &[pw.as_str()])))
                })?;
            match settings.migrate {
                MigrateMode::Auto => {
                    migrations::migrate_postgres(&pool).await?;
                }
                MigrateMode::Skip => {
                    let pending = migrations::pending_postgres(&pool).await?;
                    if !pending.is_empty() {
                        return Err(DbError::Migration(format!("pending migrations {pending:?} and WARPRA_MIGRATE=skip")).into());
                    }
                }
            }
            let saver = warpra_checkpoint_postgres::PostgresSaver::from_pool(pool.clone());
            saver.setup().await.map_err(storage)?;
            let mut store = warpra_checkpoint_postgres::PostgresStore::new(pool.clone());
            if let Some((ix, dims)) = index {
                store = store.with_index(ix, dims);
            }
            if let Some(t) = ttl {
                store = store.with_ttl(t);
            }
            store.setup().await.map_err(storage)?;
            Ok(Persistence {
                meta: Arc::new(PostgresMetaStore::new(pool.clone())),
                saver: Arc::new(saver),
                store: Arc::new(store),
                kind: BackendKind::Postgres,
                handles: BackendHandles::Postgres(pool),
                lock: None,
            })
        }
    }
}

impl Server {
    /// Start building.
    pub fn builder() -> ServerBuilder {
        ServerBuilder::default()
    }

    /// Resolved environment settings.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The validated config file.
    pub fn file_config(&self) -> &FileConfig {
        &self.file
    }

    /// Run migrations only (`migrate` subcommand).
    pub async fn migrate(&self) -> Result<(), StartupError> {
        let p = connect(&self.settings, &self.file, &self.models, true).await?;
        if let BackendHandles::Postgres(pool) = &p.handles {
            pool.close().await;
        }
        Ok(())
    }

    /// Resolve graphs (connecting MCP servers and loading OpenAPI specs) without touching the database
    /// (`check-config` subcommand). Returns `(graph_id, kind)` pairs.
    pub async fn check(&self) -> Result<Vec<(String, String)>, StartupError> {
        let tools = Arc::new(ToolSources::connect(&self.file, &self.env).await?);
        let reg = build_registry(&self.file, &self.code, self.models.clone(), &self.env, tools.clone())?;
        let checked = validate_declarative(&reg).await;
        tools.close().await;
        checked?;
        Ok(reg.ids().into_iter().map(|id| {
            let kind = if reg.get(&id).is_some_and(|g| g.policy.is_some()) { "react_agent" } else { "code" };
            (id, kind.to_string())
        }).collect())
    }

    /// Startup steps 2-5 of spec 13.1 (connect, migrate, registry, default assistants, background
    /// tasks); the returned app is ready (`/ok` answers 200).
    pub async fn app(&self) -> Result<App, StartupError> {
        let p = connect(&self.settings, &self.file, &self.models, false).await?;
        let tools = Arc::new(ToolSources::connect(&self.file, &self.env).await?);
        let registry = build_registry(&self.file, &self.code, self.models.clone(), &self.env, tools.clone())?;
        validate_declarative(&registry).await?;
        let lifecycle = Arc::new(Lifecycle::new());
        let comps = match self.components.as_ref() {
            Some(f) => f(&p.handles, &self.settings, &self.file, &self.env)?,
            None => RunComponents::default(),
        };
        let state = AppState(Arc::new(AppInner {
            meta: p.meta,
            saver: p.saver,
            store: p.store,
            backend: p.kind,
            handles: p.handles,
            registry: Arc::new(registry),
            settings: Arc::new(self.settings.clone()),
            file: Arc::new(self.file.clone()),
            deny: DenyList::new(&self.file.auth.configurable_allow),
            lifecycle: lifecycle.clone(),
            runs: comps.hooks.clone().unwrap_or_else(|| Arc::new(NoRuns)),
            run_store: comps.run_store.clone(),
            broker: comps.broker.clone(),
            cron_store: comps.cron_store.clone(),
            webhooks: comps.webhooks.clone(),
            worker_pool: comps.worker_pool.clone(),
            tools: tools.clone(),
            mount_prefix: self.file.http.mount_prefix.clone().unwrap_or_default(),
        }));
        crate::api::assistants::upsert_defaults(&state).await?;
        let router = crate::api::router(state.clone())?;
        let mut background = Vec::new();
        if let Some(h) = tools.spawn_reconnect(self.file.base_dir.clone(), lifecycle.shutdown.clone()) {
            background.push(h);
        }
        background.push(spawn_thread_ttl_sweeper(state.clone()));
        if let Some(iv) = self.file.store.ttl.as_ref().and_then(|t| t.sweep_interval_minutes) {
            background.push(warpra::store::start_ttl_sweeper(&state.store, Duration::from_secs(iv.saturating_mul(60).max(1))));
        }
        if let Some(pool) = &state.worker_pool {
            // startup recovery, then claim loop (when N_JOBS_PER_WORKER > 0), sweepers, cron scheduler
            pool.start(state.clone(), lifecycle.shutdown.clone()).await;
        }
        lifecycle.set_ready();
        Ok(App { router, state, background, _lock: p.lock })
    }

    /// Bind and serve until SIGTERM / Ctrl-C, then drain (spec 13.4).
    pub async fn serve(self) -> Result<(), StartupError> {
        let app = self.app().await?;
        let addr = format!("{}:{}", self.settings.host, self.settings.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        tracing::info!(%addr, backend = app.state.backend.as_str(), graphs = ?app.state.registry.ids(), "warpra-server listening");
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = axum::serve(listener, app.router.clone()).with_graceful_shutdown(async move {
            let _ = stop_rx.await;
        });
        let mut handle = tokio::spawn(async move { server.await });
        tokio::select! {
            r = &mut handle => {
                return match r {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(e)) => Err(StartupError::Io(e)),
                    Err(e) => Err(StartupError::Io(std::io::Error::other(e.to_string()))),
                };
            }
            _ = shutdown_signal() => {}
        }
        tracing::info!("shutdown requested; draining");
        let grace = Duration::from_secs(self.settings.shutdown_grace_seconds);
        app.state.lifecycle.begin_shutdown();
        let drain = async {
            if let Some(pool) = &app.state.worker_pool {
                pool.drain(grace).await;
            }
            let _ = stop_tx.send(());
            let _ = tokio::time::timeout(grace + Duration::from_secs(5), &mut handle).await;
        };
        tokio::select! {
            _ = drain => {}
            _ = shutdown_signal() => tracing::warn!("second signal: exiting immediately"),
        }
        app.shutdown().await;
        Ok(())
    }
}

/// Fail fast (spec 13.1 step 3): build every declarative agent once against throwaway persistence so
/// option errors (unknown interrupt nodes, bad model settings) abort startup instead of every request.
/// Agents whose optional MCP server is down are skipped (they fail with `ToolsUnavailable` until it
/// reconnects).
async fn validate_declarative(registry: &crate::registry::GraphRegistry) -> Result<(), ConfigError> {
    for id in registry.ids() {
        let Some(spec) = registry.get(&id) else { continue };
        if spec.policy.is_none() {
            continue;
        }
        let ctx = GraphContext {
            graph_id: id.clone(),
            assistant: crate::registry::AssistantView {
                assistant_id: crate::util::default_assistant_id(&id),
                version: 1,
                config: Value::Object(Default::default()),
                context: Value::Object(Default::default()),
                metadata: Value::Object(Default::default()),
            },
            checkpointer: Arc::new(InMemorySaver::new()),
            store: Arc::new(InMemoryStore::new()),
            access: crate::registry::Access::AssistantsRead,
            is_for_execution: false,
            user_id: None,
            configurable: Default::default(),
        };
        if let Err(e) = spec.factory.build(ctx).await {
            let msg = e.to_string();
            if !msg.contains("ToolsUnavailable") {
                return Err(ConfigError(format!("graphs.{id}: {msg}")));
            }
        }
    }
    Ok(())
}

fn spawn_thread_ttl_sweeper(state: AppState) -> tokio::task::JoinHandle<()> {
    let ttl = state.file.checkpointer.ttl.clone();
    let interval = Duration::from_secs(ttl.as_ref().and_then(|t| t.sweep_interval_minutes).unwrap_or(5).max(1) * 60);
    let limit = ttl.as_ref().and_then(|t| t.sweep_limit).unwrap_or(1000);
    let shutdown = state.lifecycle.shutdown.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tokio::time::sleep(interval) => {}
            }
            match crate::api::threads::sweep_expired_threads(&state, limit).await {
                Ok(0) => {}
                Ok(n) => tracing::info!(threads = n, "thread TTL sweep"),
                Err(e) => tracing::warn!(error = %e, "thread TTL sweep failed"),
            }
        }
    })
}

/// Resolves on Ctrl-C (SIGINT) or, on Unix, SIGTERM (what `docker stop` sends).
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(e) => {
                tracing::warn!(error = %e, "cannot install the SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

/// Build and serve with a ready config (spec 1.2 `run(config)`).
pub async fn run(builder: ServerBuilder) -> Result<(), StartupError> {
    builder.build()?.serve().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::env_from_map;

    #[test]
    fn backend_resolution() {
        let file = FileConfig::default();
        let s = Settings::from_env(&env_from_map([("DATABASE_URI", "postgres://u@h/db")]), None).unwrap();
        assert_eq!(backend_choice(&s, &file).unwrap(), BackendChoice::Postgres("postgres://u@h/db".into()));
        let s = Settings::from_env(&env_from_map([("WARPRA_DATABASE_URL", "sqlite:/tmp/x.db")]), None).unwrap();
        assert_eq!(backend_choice(&s, &file).unwrap(), BackendChoice::Sqlite("sqlite:/tmp/x.db".into()));
        let s = Settings::from_env(&env_from_map([("POSTGRES_URI", "mysql://x")]), None).unwrap();
        assert!(backend_choice(&s, &file).is_err());
        let s = Settings::from_env(&env_from_map::<[(&str, &str); 0], &str, &str>([]), None).unwrap();
        assert_eq!(backend_choice(&s, &file).unwrap(), BackendChoice::Memory);
    }
}
