//! SQLite checkpointer ([`SqliteSaver`]) and long-term store ([`SqliteStore`]) for `warpra`.
//!
//! The saver serialises the whole checkpoint into one BLOB of the
//! `checkpoints` table and pending writes live in `writes`. The crate also exposes the shared
//! saver [`conformance`] suite, which is run against `InMemorySaver`, [`SqliteSaver`] and (with a
//! live database) the Postgres saver; [`store_conformance`] does the same for store `batch` and TTL.

#![warn(missing_docs)]

pub mod conformance;
pub mod store_conformance;
mod paths;
mod saver;
mod store;

pub use saver::{build_list_query, SqlParam, SqliteSaver, SETUP_STATEMENTS};
pub use store::{SqliteStore, STORE_MIGRATIONS};

pub(crate) fn storage_err(e: sqlx::Error) -> nexura_core::NexuraError {
    nexura_core::NexuraError::Storage(e.to_string())
}
