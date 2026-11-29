# warpra-checkpoint-sqlite

SQLite persistence for `warpra`: `SqliteSaver` (a `CheckpointSaver`) and `SqliteStore` (a `BaseStore`).
One file, WAL mode, schema created on first use.

```rust
use std::sync::Arc;
use warpra_checkpoint_sqlite::SqliteSaver;

# async fn demo() -> nexura_core::Result<()> {
let saver = Arc::new(SqliteSaver::from_path("checkpoints.db").await?);
// or SqliteSaver::in_memory().await?
// graph.compile(CompileOpts::new().checkpointer(saver))
# Ok(()) }
```

## What it does

* Checkpoints and pending writes per thread and namespace, listed newest first with filters on
  namespace, checkpoint id, `before`, `limit` and metadata. Filter keys are validated and values are
  bound parameters.
* Thread maintenance: `delete_thread`, `copy_thread`, `delete_for_runs` and
  `prune(thread_ids, PruneStrategy::{KeepLatest, Delete})`.
* `SqliteStore`: namespaced JSON items with filters (`$eq $ne $gt $gte $lt $lte`), prefix matching,
  `list_namespaces`, optional vector search (cosine similarity computed in Rust, no extension needed),
  `batch` operations and TTL with refresh on read and a background sweeper.
* `conformance` and `store_conformance`: shared test suites any `CheckpointSaver` or store backend can run.

Documentation: https://warpra.liceron.in/docs/concepts/checkpoints/
