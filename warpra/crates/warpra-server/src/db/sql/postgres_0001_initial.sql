-- warpra-server schema v1 (spec 12.2). `has_next` on threads is an addition (input of thread status rule 3).
CREATE TABLE nexura_lgs_assistants (
  assistant_id UUID PRIMARY KEY, graph_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT,
  config JSONB NOT NULL, context JSONB NOT NULL, metadata JSONB NOT NULL, version INTEGER NOT NULL,
  is_default BOOLEAN NOT NULL DEFAULT FALSE, created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL);
CREATE INDEX nexura_lgs_assistants_graph ON nexura_lgs_assistants (graph_id);
CREATE INDEX nexura_lgs_assistants_meta ON nexura_lgs_assistants USING GIN (metadata jsonb_path_ops);

CREATE TABLE nexura_lgs_assistant_versions (
  assistant_id UUID NOT NULL REFERENCES nexura_lgs_assistants ON DELETE CASCADE, version INTEGER NOT NULL,
  graph_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT, config JSONB NOT NULL, context JSONB NOT NULL,
  metadata JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (assistant_id, version));

CREATE TABLE nexura_lgs_threads (
  thread_id UUID PRIMARY KEY, metadata JSONB NOT NULL, status TEXT NOT NULL, graph_id TEXT,
  "values" JSONB, interrupts JSONB NOT NULL DEFAULT '{}', has_next BOOLEAN NOT NULL DEFAULT FALSE,
  last_error JSONB, last_config JSONB, last_context JSONB,
  temporary BOOLEAN NOT NULL DEFAULT FALSE, ttl_strategy TEXT, ttl_minutes DOUBLE PRECISION, expires_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL, state_updated_at TIMESTAMPTZ NOT NULL);
CREATE INDEX nexura_lgs_threads_meta ON nexura_lgs_threads USING GIN (metadata jsonb_path_ops);
CREATE INDEX nexura_lgs_threads_values ON nexura_lgs_threads USING GIN ("values" jsonb_path_ops);
CREATE INDEX nexura_lgs_threads_status ON nexura_lgs_threads (status, created_at);
CREATE INDEX nexura_lgs_threads_expiry ON nexura_lgs_threads (expires_at) WHERE expires_at IS NOT NULL;

CREATE TABLE nexura_lgs_runs (
  run_id UUID PRIMARY KEY, thread_id UUID NOT NULL REFERENCES nexura_lgs_threads ON DELETE CASCADE,
  assistant_id UUID NOT NULL, status TEXT NOT NULL, metadata JSONB NOT NULL, kwargs JSONB NOT NULL,
  multitask_strategy TEXT NOT NULL, cancel_reason TEXT, cancel_requested TEXT,
  run_at TIMESTAMPTZ NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, worker_id TEXT, lease_expires_at TIMESTAMPTZ,
  started_at TIMESTAMPTZ, ended_at TIMESTAMPTZ, output JSONB, error JSONB, webhook TEXT,
  next_seq BIGINT NOT NULL DEFAULT 1, log_truncated BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL);
CREATE INDEX nexura_lgs_runs_thread ON nexura_lgs_runs (thread_id, created_at DESC);
CREATE INDEX nexura_lgs_runs_due ON nexura_lgs_runs (run_at, created_at) WHERE status = 'pending';
CREATE UNIQUE INDEX nexura_lgs_runs_one_running ON nexura_lgs_runs (thread_id) WHERE status = 'running';
CREATE INDEX nexura_lgs_runs_lease ON nexura_lgs_runs (lease_expires_at) WHERE status = 'running';
CREATE INDEX nexura_lgs_runs_assistant ON nexura_lgs_runs (assistant_id);

CREATE TABLE nexura_lgs_run_events (
  run_id UUID NOT NULL REFERENCES nexura_lgs_runs ON DELETE CASCADE, seq BIGINT NOT NULL, event TEXT NOT NULL,
  data JSONB, created_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (run_id, seq));

CREATE TABLE nexura_lgs_crons (
  cron_id UUID PRIMARY KEY, assistant_id UUID NOT NULL,
  thread_id UUID REFERENCES nexura_lgs_threads ON DELETE CASCADE, schedule TEXT NOT NULL, timezone TEXT,
  end_time TIMESTAMPTZ, enabled BOOLEAN NOT NULL, payload JSONB NOT NULL, metadata JSONB NOT NULL,
  on_run_completed TEXT, user_id TEXT, next_run_date TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL);
CREATE INDEX nexura_lgs_crons_due ON nexura_lgs_crons (next_run_date) WHERE enabled;
