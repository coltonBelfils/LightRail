CREATE TABLE model_profiles (
    id                  TEXT PRIMARY KEY,
    tuning              TEXT NOT NULL DEFAULT 'speed' CHECK (tuning IN ('speed', 'accuracy')), -- which of the model's two tunings (§4.3 item 2)
    gguf_path           TEXT NOT NULL,
    llama_commit        TEXT NOT NULL, -- build the profile was tuned on
    total_params_b      REAL,
    active_params_b     REAL,
    ctx_size            INTEGER NOT NULL,
    kv_type_k           TEXT NOT NULL DEFAULT 'q8_0', -- --cache-type-k
    kv_type_v           TEXT NOT NULL DEFAULT 'f16',  -- --cache-type-v; quantized only with flash_attn = 1
    flash_attn          INTEGER NOT NULL DEFAULT 0,
    ubatch              INTEGER NOT NULL DEFAULT 512, -- -ub
    swa_full            INTEGER NOT NULL DEFAULT 0, -- 1 when --swa-full is required for KV restore
    eval_only           INTEGER NOT NULL DEFAULT 0, -- 1 when onboarded below min_ctx; cannot be activated
    sandbox_mem_mib     INTEGER NOT NULL DEFAULT 768,
    threads_gen         INTEGER NOT NULL,
    threads_batch       INTEGER NOT NULL,
    speculative_mode    TEXT NOT NULL, -- a --spec-type value
    spec_ngram_mod_n_min INTEGER,      -- --spec-ngram-mod-n-min; NULL keeps the build's default
    spec_ngram_mod_n_max INTEGER,      -- --spec-ngram-mod-n-max; NULL keeps the build's default
    draft_gguf_path     TEXT,
    think_start_tag     TEXT,          -- NULL for non-thinking models
    think_end_tags_json TEXT,          -- ordered; the first is forced
    grammar_triggers_json TEXT,        -- JSON array of server_grammar_trigger objects
    preserved_tokens_json TEXT,        -- JSON array of special-token strings
    client_budget       INTEGER NOT NULL DEFAULT 0, -- 1 when the template prefills the start tag: two-request think-cap (§4.4)
    phase_caps_json     TEXT,          -- per-phase cap defaults (§8); NULL or a missing key keeps the built-in default
    peak_rss_mib        INTEGER,
    eval_pass_rate      REAL,
    avg_gen_tps         REAL,          -- heat-soaked
    avg_prompt_tps      REAL,          -- heat-soaked
    rates_json          TEXT,          -- heat-soaked prompt and generation tok/s at several context depths (§4.3 item 4)
    is_active           INTEGER NOT NULL DEFAULT 0, -- the primary model (§8.6)
    is_secondary        INTEGER NOT NULL DEFAULT 0, -- the escalation secondary (§8.6)
    tuned_at            TEXT NOT NULL,
    CHECK (NOT (is_active = 1 AND is_secondary = 1))
);
CREATE UNIQUE INDEX model_profiles_single_active ON model_profiles(is_active) WHERE is_active = 1;
CREATE UNIQUE INDEX model_profiles_single_secondary ON model_profiles(is_secondary) WHERE is_secondary = 1;

CREATE TABLE ast_blobs (
    blake3              TEXT PRIMARY KEY,
    lang                TEXT NOT NULL,
    byte_size           INTEGER NOT NULL,
    outline_compact     TEXT NOT NULL,
    imports_json        TEXT NOT NULL,
    indexed_at          TEXT NOT NULL
);

CREATE TABLE ast_symbols (
    blob_hash           TEXT NOT NULL REFERENCES ast_blobs(blake3) ON DELETE CASCADE,
    symbol_path         TEXT NOT NULL,
    kind                TEXT NOT NULL,
    signature           TEXT NOT NULL,
    doc_head            TEXT,
    start_line          INTEGER NOT NULL,
    end_line            INTEGER NOT NULL,
    start_byte          INTEGER NOT NULL,
    end_byte            INTEGER NOT NULL,
    refs_json           TEXT NOT NULL,
    PRIMARY KEY (blob_hash, start_byte, symbol_path)
);
CREATE INDEX ast_symbols_path ON ast_symbols(symbol_path);

CREATE TABLE runs (
    id                      TEXT PRIMARY KEY,
    client_request_id       TEXT,          -- opaque caller-chosen ID, never interpreted (§11.1)
    request_hash            TEXT,          -- BLAKE3 of the canonical request body
    kind                    TEXT NOT NULL DEFAULT 'task', -- 'task' | 'chat' | 'eval'
    priority                INTEGER NOT NULL DEFAULT 1,   -- 0 interactive, 1 normal, 2 background
    status                  TEXT NOT NULL CHECK (status IN ('queued','running','paused','done','escalated','failed','canceled')),
    phase                   TEXT NOT NULL CHECK (phase IN ('ORIENT','PLAN','ACT','VERIFY','DECIDE','DIAGNOSE','REVIEW')),
    spec_json               TEXT NOT NULL, -- Full TaskPacket, including amendments
    model_id                TEXT,          -- set when the run starts; the secondary's ID after a retry (§8.6)
    attempt                 INTEGER NOT NULL DEFAULT 1, -- 2 during the retry on the secondary
    attempts_json           TEXT,          -- one entry per finished attempt (§8.6)
    phase_caps_json         TEXT,          -- effective phase caps of the current attempt, fixed when it starts (§8)
    baseline_manifest_hash  TEXT,          -- captured right after staging, before any command runs
    final_manifest_hash     TEXT,          -- baseline, best partial, or final workspace manifest
    turns_used              INTEGER NOT NULL DEFAULT 0,
    verify_attempts         INTEGER NOT NULL DEFAULT 0,
    verify_passed           INTEGER NOT NULL DEFAULT 0,
    verification            TEXT,          -- 'fail_to_pass'|'new_symbol_only'|'regression_only'|'no_regression'|'none'
    evidence_json           TEXT,          -- supporting test IDs, each 'existing' or 'added'
    bank_snapshot_json      TEXT,          -- entry_id -> package_hash pinned at ORIENT
    baseline_json           TEXT,          -- exit codes and per-test results, keyed by verify command
    criteria_json           TEXT,          -- REVIEW report
    recovery_count          INTEGER NOT NULL DEFAULT 0, -- incremented BEFORE re-exec; reset on commit
    input_tokens            INTEGER NOT NULL DEFAULT 0,
    cached_tokens           INTEGER NOT NULL DEFAULT 0,
    cache_miss_tokens       INTEGER NOT NULL DEFAULT 0,
    output_tokens           INTEGER NOT NULL DEFAULT 0,
    think_tokens            INTEGER NOT NULL DEFAULT 0,
    tokens_saved_est        INTEGER NOT NULL DEFAULT 0,
    active_ms               INTEGER NOT NULL DEFAULT 0, -- excludes queue time and downtime
    escalation_reason       TEXT,          -- reason code for 'escalated' and 'failed' (§11.1)
    resolution_report       TEXT,
    response_text           TEXT,          -- 'inline' runs only
    unified_diff            TEXT,
    changed_files_json      TEXT,
    created_at              TEXT NOT NULL,
    started_at              TEXT,
    finished_at             TEXT
);
CREATE INDEX runs_queue ON runs(status, priority, created_at);
CREATE UNIQUE INDEX runs_single_running ON runs(status) WHERE status = 'running';
CREATE UNIQUE INDEX runs_client_request ON runs(client_request_id) WHERE client_request_id IS NOT NULL;

CREATE TABLE service_state (          -- survives restarts, e.g. 'queue_pause:manual'
    key                 TEXT PRIMARY KEY,
    value               TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE run_frames (
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    frame_id            INTEGER NOT NULL, -- 0 = root; monotonic per run
    parent_frame_id     INTEGER,
    depth               INTEGER NOT NULL,
    goal                TEXT NOT NULL,    -- the job title for the root frame
    max_turns           INTEGER NOT NULL,
    pushed_at_turn_no   INTEGER NOT NULL,
    popped_at_turn_no   INTEGER,
    parent_prompt_hash  TEXT,             -- NULL only for the root frame
    parent_kv_path      TEXT,             -- turn-uniqued snapshot path (<run_id>_frame_<parent>_t<turn>.bin)
    PRIMARY KEY (run_id, frame_id),
    CHECK (frame_id = 0 OR (parent_frame_id IS NOT NULL AND parent_prompt_hash IS NOT NULL))
);

CREATE TABLE run_turns (              -- turn journal and full-output archive
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    turn_no             INTEGER NOT NULL,
    frame_id            INTEGER NOT NULL DEFAULT 0,
    frame_depth         INTEGER NOT NULL DEFAULT 0,
    phase               TEXT NOT NULL CHECK (phase IN ('ORIENT','PLAN','ACT','VERIFY','DECIDE','DIAGNOSE','REVIEW')),
    state               TEXT NOT NULL CHECK (state IN ('started','committed')),
    think_text          TEXT,
    action_json         TEXT NOT NULL,
    observation         TEXT,
    rendered_tokens_blob BLOB,         -- exact int32/varint delta tokens appended for this turn
    prompt_hash         TEXT,          -- BLAKE3 of full token-ID prompt after this turn
    manifest_hash       TEXT,          -- workspace state after this turn
    prompt_tokens       INTEGER,       -- total prompt length sent to /completion
    evaluated_tokens    INTEGER,       -- timings.prompt_n (uncached newly evaluated tokens)
    output_tokens       INTEGER,
    started_at          TEXT NOT NULL,
    committed_at        TEXT,
    PRIMARY KEY (run_id, turn_no)
);
CREATE INDEX run_turns_manifest ON run_turns(manifest_hash);

CREATE TABLE run_registers (
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    slot                TEXT NOT NULL, -- 'plan'|'interfaces'|'invariants'|'graveyard'
    turn_no             INTEGER NOT NULL,
    content             TEXT NOT NULL,
    PRIMARY KEY (run_id, slot, turn_no)
);

CREATE TABLE run_compactions (        -- scoped per frame so child compactions never corrupt root recovery
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    frame_id            INTEGER NOT NULL DEFAULT 0,
    after_turn_no       INTEGER NOT NULL,
    block_text          TEXT NOT NULL,
    block_tokens_blob   BLOB,
    PRIMARY KEY (run_id, frame_id, after_turn_no)
);

CREATE TABLE run_messages (           -- steering
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    text                TEXT NOT NULL,
    replan              INTEGER NOT NULL DEFAULT 0,
    interrupt           INTEGER NOT NULL DEFAULT 0,
    amend_json          TEXT,
    applied_turn_no     INTEGER,       -- NULL until applied; 0 if amended while queued
    created_at          TEXT NOT NULL
);

CREATE TABLE run_events (             -- backs SSE resume and the dashboard timeline
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT REFERENCES runs(id) ON DELETE CASCADE,
    type                TEXT NOT NULL,
    data_json           TEXT NOT NULL,
    created_at          TEXT NOT NULL
);
CREATE INDEX run_events_run ON run_events(run_id, id);

CREATE TABLE manifests (
    hash                TEXT PRIMARY KEY,
    files_json          TEXT NOT NULL, -- [{path, blake3, size, mode}]
    created_at          TEXT NOT NULL
);

CREATE TABLE run_manifests (          -- identical trees share one manifest; every run using it has a row here
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    manifest_hash       TEXT NOT NULL REFERENCES manifests(hash),
    PRIMARY KEY (run_id, manifest_hash)
);
CREATE INDEX run_manifests_hash ON run_manifests(manifest_hash);

CREATE TABLE kv_files (
    path                TEXT PRIMARY KEY,
    run_id              TEXT REFERENCES runs(id) ON DELETE CASCADE, -- NULL for a model's Zone 0 file
    model_id            TEXT NOT NULL,
    llama_commit        TEXT NOT NULL,
    ctx_size            INTEGER NOT NULL,
    kv_type_k           TEXT NOT NULL,
    kv_type_v           TEXT NOT NULL,
    flash_attn          INTEGER NOT NULL,
    swa_full            INTEGER NOT NULL DEFAULT 0,
    prefix_hash         TEXT NOT NULL,
    n_tokens            INTEGER NOT NULL,
    byte_size           INTEGER NOT NULL, -- n_written at save; checked before restore
    created_at          TEXT NOT NULL
);

CREATE TABLE episodic_attempts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt_no          INTEGER NOT NULL,
    hypothesis          TEXT NOT NULL,
    ast_state_hash      TEXT NOT NULL,
    manifest_hash       TEXT NOT NULL,
    touched_files       TEXT NOT NULL,
    touched_symbols     TEXT NOT NULL,
    exit_code           INTEGER NOT NULL, -- 0 passed; 124 timeout; 137 killed; else first failing step
    tests_passed        INTEGER,
    tests_failed        INTEGER,
    error_fingerprint   TEXT,
    diagnostic_card     TEXT NOT NULL, -- '' when passed
    created_at          TEXT NOT NULL,
    UNIQUE (run_id, attempt_no)
);

CREATE TABLE bank_entries (
    rowid_id            INTEGER PRIMARY KEY, -- stable across VACUUM for bank_fts rowid joins
    id                  TEXT NOT NULL CHECK (id GLOB '[a-z]*' AND id NOT GLOB '*[^a-z0-9_]*'),
    state               TEXT NOT NULL CHECK (state IN ('verified', 'staging', 'quarantine')),
    version             INTEGER NOT NULL DEFAULT 1,
    quarantine_reason   TEXT,
    mode                TEXT NOT NULL CHECK (mode IN ('inspect', 'transform', 'snippet', 'card')),
    languages_json      TEXT NOT NULL, -- JSON array e.g. ["go"] or ["*"]
    title               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    manifest_toml       TEXT NOT NULL,
    package_hash        TEXT NOT NULL, -- immutable payload at bank/packages/<id>/<package_hash>/
    invocations         INTEGER NOT NULL DEFAULT 0,
    exec_errors         INTEGER NOT NULL DEFAULT 0,
    runs_used           INTEGER NOT NULL DEFAULT 0, -- reporting only
    runs_passed         INTEGER NOT NULL DEFAULT 0, -- reporting only
    lines_survived      INTEGER NOT NULL DEFAULT 0,
    tokens_saved_est    INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    UNIQUE (id, state)
);

CREATE VIRTUAL TABLE bank_fts USING fts5(
    id UNINDEXED,
    state UNINDEXED,
    title,
    summary,
    keywords_and_imports,
    tokenize = 'porter unicode61'
);
-- bank_fts is updated in the same transaction as bank_entries (matching rowid = bank_entries.rowid_id).
-- bm25() takes one weight per column, INCLUDING unindexed columns:
--   ORDER BY bm25(bank_fts, 0.0, 0.0, 5.0, 2.0, 3.0)   -- more negative is better
