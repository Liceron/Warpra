# warpra-checkpoint-postgres

PostgreSQL persistence for `warpra`: `PostgresSaver` (a `CheckpointSaver`) and `PostgresStore` (a `BaseStore`).

```rust
use warpra_checkpoint_postgres::PostgresSaver;

# async fn demo() -> nexura_core::Result<()> {
let saver = PostgresSaver::connect("postgres://user:pass@localhost/db").await?;
saver.setup().await?; // runs the migrations; safe to call every start
# Ok(()) }
```

## What it does

* Checkpoints, pending writes and per-channel blobs. Small values stay inline in JSONB; larger channel
  values are stored once per version.
* Listing with JSONB metadata filters, thread maintenance (`delete_thread`, `copy_thread`,
  `delete_for_runs`, `prune`) including blob garbage collection.
* `PostgresStore`: namespaced JSON items with SQL filters, prefix matching, `list_namespaces`, `batch`
  operations and TTL with a background sweeper. With the pgvector extension, vector search runs in SQL
  with an HNSW index; without it, embeddings are stored as `REAL[]` and ranked in Rust.

## Tests

Unit tests run without a database. The live suite runs against a real server, each test in its own schema:

```sh
NEXURA_TEST_POSTGRES_URL=postgres://... cargo test -p warpra-checkpoint-postgres -- --ignored
```

Documentation: https://warpra.liceron.in/docs/concepts/checkpoints/
