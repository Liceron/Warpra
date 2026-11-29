-- warpra-server schema v1 (spec 12.2, SQLite types: TEXT for uuid / json / RFC 3339 timestamps,
-- INTEGER for booleans). `has_next` on threads is an addition (input of thread status rule 3).
CREATE TABLE nexura_lgs_assistants (
  assistant_id TEXT PRIMARY KEY, graph_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT,
  config TEXT NOT NULL, context TEXT NOT NULL, metadata TEXT NOT NULL, version INTEGER NOT NULL,
  is_default INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX nexura_lgs_assistants_graph ON nexura_lgs_assistants (graph_id);

CREATE TABLE nexura_lgs_assistant_versions (
  assistant_id TEXT NOT NULL REFERENCES nexura_lgs_assistants ON DELETE CASCADE, version INTEGER NOT NULL,
  graph_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT, config TEXT NOT NULL, context TEXT NOT NULL,
  metadata TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (assistant_id, version));

CREATE TABLE nexura_lgs_threads (
  thread_id TEXT PRIMARY KEY, metadata TEXT NOT NULL, status TEXT NOT NULL, graph_id TEXT,
  "values" TEXT, interrupts TEXT NOT NULL DEFAULT '{}', has_next INTEGER NOT NULL DEFAULT 0,
  last_error TEXT, last_config TEXT, last_context TEXT,
  temporary INTEGER NOT NULL DEFAULT 0, ttl_strategy TEXT, ttl_minutes REAL, expires_at TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, state_updated_at TEXT NOT NULL);
CREATE INDEX nexura_lgs_threads_status ON nexura_lgs_threads (status, created_at);
CREATE INDEX nexura_lgs_threads_expiry ON nexura_lgs_threads (expires_at) WHERE expires_at IS NOT NULL;

CREATE TABLE nexura_lgs_runs (
  run_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL REFERENCES nexura_lgs_threads ON DELETE CASCADE,
  assistant_id TEXT NOT NULL, status TEXT NOT NULL, metadata TEXT NOT NULL, kwargs TEXT NOT NULL,
  multitask_strategy TEXT NOT NULL, cancel_reason TEXT, cancel_requested TEXT,
  run_at TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, worker_id TEXT, lease_expires_at TEXT,
  started_at TEXT, ended_at TEXT, output TEXT, error TEXT, webhook TEXT,
  next_seq INTEGER NOT NULL DEFAULT 1, log_truncated INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX nexura_lgs_runs_thread ON nexura_lgs_runs (thread_id, created_at DESC);
CREATE INDEX nexura_lgs_runs_due ON nexura_lgs_runs (run_at, created_at) WHERE status = 'pending';
CREATE UNIQUE INDEX nexura_lgs_runs_one_running ON nexura_lgs_runs (thread_id) WHERE status = 'running';
CREATE INDEX nexura_lgs_runs_assistant ON nexura_lgs_runs (assistant_id);

CREATE TABLE nexura_lgs_run_events (
  run_id TEXT NOT NULL REFERENCES nexura_lgs_runs ON DELETE CASCADE, seq INTEGER NOT NULL, event TEXT NOT NULL,
  data TEXT, created_at TEXT NOT NULL, PRIMARY KEY (run_id, seq));

CREATE TABLE nexura_lgs_crons (
  cron_id TEXT PRIMARY KEY, assistant_id TEXT NOT NULL,
  thread_id TEXT REFERENCES nexura_lgs_threads ON DELETE CASCADE, schedule TEXT NOT NULL, timezone TEXT,
  end_time TEXT, enabled INTEGER NOT NULL, payload TEXT NOT NULL, metadata TEXT NOT NULL,
  on_run_completed TEXT, user_id TEXT, next_run_date TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX nexura_lgs_crons_due ON nexura_lgs_crons (next_run_date) WHERE enabled = 1;
