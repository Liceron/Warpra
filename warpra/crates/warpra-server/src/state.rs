//! Shared application state and the readiness / shutdown lifecycle (spec 13).

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use warpra::{BaseStore, CheckpointSaver};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::auth::DenyList;
use crate::config::{FileConfig, Settings};
use crate::db::{AssistantRow, BackendKind, MetaStore};
use crate::error::ApiError;
use crate::queue::RunHooks;
use crate::registry::{AssistantView, GraphRegistry, ToolSources};

/// Readiness and shutdown flags (spec 13.1 step 6, 13.4).
#[derive(Debug, Default)]
pub struct Lifecycle {
    ready: AtomicBool,
    draining: AtomicBool,
    /// Fires when shutdown starts (stop claiming, schedulers, sweepers).
    pub shutdown: CancellationToken,
}

impl Lifecycle {
    /// Not ready, not draining.
    pub fn new() -> Self {
        Self::default()
    }
    /// Startup finished: `/ok` may answer 200.
    pub fn set_ready(&self) {
        self.ready.store(true, Ordering::SeqCst);
    }
    /// True after startup and before shutdown.
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst) && !self.is_draining()
    }
    /// Start draining: `/ok` and new requests answer 503, background tasks stop.
    pub fn begin_shutdown(&self) {
        self.draining.store(true, Ordering::SeqCst);
        self.shutdown.cancel();
    }
    /// True once shutdown started.
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }
}

/// Database handles for the run builder (pools are shared with the checkpointer and the store).
#[derive(Clone, Debug)]
pub enum BackendHandles {
    /// Memory.
    Memory(Arc<crate::db::MemoryMetaStore>),
    /// SQLite pool.
    Sqlite(sqlx::SqlitePool),
    /// Postgres pool.
    Postgres(sqlx::PgPool),
}

/// The run machinery supplied by [`crate::ServerBuilder::run_components`]; every part is optional.
#[derive(Clone, Default)]
pub struct RunComponents {
    /// Hooks used by thread / assistant routes (default [`crate::queue::NoRuns`]).
    pub hooks: Option<Arc<dyn RunHooks>>,
    /// Run / event queries.
    pub run_store: Option<Arc<dyn crate::queue::RunStore>>,
    /// Stream fan-out.
    pub broker: Option<Arc<dyn crate::broker::StreamBroker>>,
    /// Cron queries.
    pub cron_store: Option<Arc<dyn crate::cron::CronStore>>,
    /// Webhook delivery.
    pub webhooks: Option<Arc<dyn crate::webhook::WebhookSender>>,
    /// Worker pool.
    pub worker_pool: Option<Arc<dyn crate::worker::WorkerPool>>,
}

/// Everything handlers need. Cheap to clone.
#[derive(Clone)]
pub struct AppState(pub Arc<AppInner>);

/// The contents of [`AppState`].
pub struct AppInner {
    /// Assistants / threads tables.
    pub meta: Arc<dyn MetaStore>,
    /// Checkpointer.
    pub saver: Arc<dyn CheckpointSaver>,
    /// Long-term store.
    pub store: Arc<dyn BaseStore>,
    /// Backend kind.
    pub backend: BackendKind,
    /// Pools / maps for run and cron stores.
    pub handles: BackendHandles,
    /// Graphs.
    pub registry: Arc<GraphRegistry>,
    /// Environment settings.
    pub settings: Arc<Settings>,
    /// Config file.
    pub file: Arc<FileConfig>,
    /// Deny-list.
    pub deny: DenyList,
    /// Readiness / shutdown.
    pub lifecycle: Arc<Lifecycle>,
    /// Run machinery hooks ([`crate::queue::NoRuns`] until the run builder supplies its own).
    pub runs: Arc<dyn RunHooks>,
    /// Run / event queries ([`RunComponents::run_store`]).
    pub run_store: Option<Arc<dyn crate::queue::RunStore>>,
    /// Stream fan-out.
    pub broker: Option<Arc<dyn crate::broker::StreamBroker>>,
    /// Cron queries.
    pub cron_store: Option<Arc<dyn crate::cron::CronStore>>,
    /// Webhook delivery.
    pub webhooks: Option<Arc<dyn crate::webhook::WebhookSender>>,
    /// Worker pool (started at startup when `WARPRA_N_JOBS_PER_WORKER > 0`, drained on SIGTERM).
    pub worker_pool: Option<Arc<dyn crate::worker::WorkerPool>>,
    /// MCP / OpenAPI tool sources.
    pub tools: Arc<ToolSources>,
    /// Route prefix (`""` or `/api`).
    pub mount_prefix: String,
}

impl Deref for AppState {
    type Target = AppInner;
    fn deref(&self) -> &AppInner {
        &self.0
    }
}

impl AppState {
    /// The view of an assistant row passed to factories.
    pub fn assistant_view(a: &AssistantRow) -> AssistantView {
        AssistantView {
            assistant_id: a.assistant_id,
            version: a.version,
            config: a.config.clone(),
            context: a.context.clone(),
            metadata: serde_json::Value::Object(a.metadata.clone()),
        }
    }

    /// Resolve an `assistant_id` value (spec 4.1): a UUID is looked up; otherwise a registered graph id
    /// resolves to that graph's default assistant; else 404.
    pub async fn resolve_assistant(&self, id_or_graph: &str) -> Result<AssistantRow, ApiError> {
        if let Ok(u) = Uuid::parse_str(id_or_graph) {
            return self.meta.get_assistant(u).await?.ok_or_else(|| ApiError::assistant_not_found(u));
        }
        if self.registry.contains(id_or_graph) {
            let id = crate::util::default_assistant_id(id_or_graph);
            return self.meta.get_assistant(id).await?.ok_or_else(|| ApiError::assistant_not_found(id_or_graph));
        }
        Err(ApiError::assistant_not_found(id_or_graph))
    }

    /// Path with the mount prefix (for `Location` headers).
    pub fn prefixed(&self, path: &str) -> String {
        format!("{}{path}", self.mount_prefix)
    }
}
