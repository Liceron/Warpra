//! PostgreSQL checkpointer ([`PostgresSaver`]) and long-term store ([`PostgresStore`]) for
//! `warpra`.
//!
//! All SQL is produced by small pure functions (`build_*`, [`split_checkpoint`],
//! [`merge_checkpoint`], [`MIGRATIONS`], ...) that are unit-tested without a database. Tests that
//! need a live server are `#[ignore]`d and read `NEXURA_TEST_POSTGRES_URL`.

#![warn(missing_docs)]

mod saver;
mod store;

pub use saver::{
    build_get_query, build_list_query, build_put_writes_sql, merge_checkpoint, sanitize_metadata, split_checkpoint, BlobRow, PgParam, PostgresSaver, MIGRATIONS,
    PUT_BLOB_SQL, PUT_CHECKPOINT_SQL,
};
pub use store::{
    STORE_REFRESH_SQL, STORE_SWEEP_SQL,
    build_list_namespaces_query, build_search_query, escape_like, namespace_match_pattern, store_migrations, vector_literal, vector_migrations, PostgresStore, VectorBackend,
    STORE_UPSERT_SQL,
};

pub(crate) fn storage_err(e: sqlx::Error) -> nexura_core::NexuraError {
    nexura_core::NexuraError::Storage(e.to_string())
}

pub(crate) fn bind_params<'q>(
    mut q: sqlx::query::Query<'q, sqlx::Postgres, sqlx::postgres::PgArguments>,
    params: &'q [PgParam],
) -> sqlx::query::Query<'q, sqlx::Postgres, sqlx::postgres::PgArguments> {
    for p in params {
        q = match p {
            PgParam::Text(s) => q.bind(s.as_str()),
            PgParam::Int(i) => q.bind(*i),
            PgParam::Json(v) => q.bind(v),
            PgParam::TextArray(a) => q.bind(a.as_slice()),
            PgParam::Time(t) => q.bind(*t),
            PgParam::Null => q.bind(Option::<String>::None),
        };
    }
    q
}
