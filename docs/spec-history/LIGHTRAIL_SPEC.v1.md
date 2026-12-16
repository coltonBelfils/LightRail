# LightRail — Technical Architecture & Complete Specification

**Target Host:** `lenovo-llm` (Headless Debian 13, Intel Core i7-8550U 4C/8T AVX2, 16 GB DDR4-2400 / ~15.0 GiB usable RAM, NVMe SSD)  
**Implementation Language:** Go (1.23+, single daemon binary `lightraild` + CLI `lr`, `GOMEMLIMIT=96MiB`)  
**Inference Backend:** Managed local `llama-server` (`llama.cpp` C++/AVX2 child process on `127.0.0.1`)  
**Upstream Orchestrator:** Raspberry Pi (`ptm` / LAN orchestrator owning Git repositories, branches, merges, scheduling, and task dispatch)  
**Cloud Boundary:** Strictly air-gapped from paid cloud LLM APIs (`lightraild` never calls external cloud models; external humans/cloud sessions populate and curate LightRail's Living Capability Bank over LAN REST/MCP).

---

## 1. Design Philosophy & Hardware Physics

LightRail is an **on-box coding exocortex and execution harness** purpose-built to turn a memory- and bandwidth-constrained local CPU server (`lenovo-llm`) into a reliable 24/7 software engineering appliance on the local network.

### 1.1 Physical Constraints Driving Every Design Choice
1. **Strict 15.0 GiB Usable RAM Envelope**:
   * A capable 16B–21B sparse Mixture-of-Experts (MoE) coding model in 4-bit GGUF consumes **10.4–13.8 GB** of RAM.
   * Linux kernel + buffers need ~0.6 GiB; sandboxed test runners (`go test`, `pytest`) need up to `512–768 MiB` transient headroom.
   * Therefore, `lightraild` itself **must stay under `<64 MiB` steady-state RSS** (`GOMEMLIMIT=96MiB`), never spawn persistent 500 MB Language Server (`gopls`/`pyright`) daemons, and quantize KV caches (`q8_0`) so **12,288–24,576 context tokens** fit safely without touching swap.
2. **CPU Memory-Bandwidth Physics (~15–25 tok/s prefill, ~5–12 tok/s generation)**:
   * Uncached 8,000-token prompt prefills cost minutes of wall time. **KV-cache prefix byte stability is sacred.**
   * Verbose uncontrolled `<think>` traces starve output token budgets. **Reasoning tokens must be phase-budgeted.**
   * Every 400-line boilerplate block or multi-file trace offloaded from neural token generation into a **deterministic Capability Bank script, `ast-grep` codemod, or blueprint** saves 1–2 minutes of wall time and eliminates syntax/logic hallucinations.
3. **Strict Separation of Responsibilities (Pi vs. `lenovo-llm`)**:
   * **Raspberry Pi (Outer Layer / `ptm`)**: Owns canonical Git repositories, branch policy, commits, merges, PRs, GitHub/remote credentials, multi-task queues, idle scheduling, and escalation routing.
   * **`lenovo-llm` (`lightraild`)**: Owns single-task isolated NVMe workspace staging, multi-turn code intelligence, artificial context paging, the Living Capability Bank (`inspect` reasoning tools + `transform` codemods + `snippet` templates + `card` pitfalls), sandboxed test verification, and returning a **verified Unified Diff Patch + Modified File Bundle + Telemetry Receipt**.
   * **The LLM inside LightRail never sees or invokes `git`.**

---

## 2. Workspace Architecture: Local NVMe Execution Without LLM Git Access

### 2.1 Why Files Materialize on `lenovo-llm`'s Local NVMe SSD
Running an LLM against raw text snippets in prompts (without files on disk) prevents repo-wide `tree-sitter` indexing, `ripgrep`, `ast-grep` codemods, diagnostic `inspect` scripts, and local `go test` / `pytest` verification. Conversely, editing files remotely over Wi-Fi (NFS/SSHFS to the Pi) introduces 20x–50x filesystem `stat()/open()` latency during Go/Python builds and overloads the Pi's CPU/RAM during compilation.

LightRail therefore materializes an **ephemeral, isolated working directory on `lenovo-llm`'s local NVMe SSD** for each run, while keeping all Git workflow authority on the Pi.

### 2.2 Pluggable `WorkspaceSource` Transport Modes
Callers (`ptm` on the Pi, `lr` CLI on a laptop, MCP clients, or text-only callers) supply one of four workspace sources when starting a run:

1. **`git_ref` *(Primary Pi -> LightRail LAN Transport)***:
   * Payload: `{ "type": "git_ref", "repo_url": "http://pi.lan:PORT/repos/foo.git", "commit_sha": "<40-hex>", "subpath": "" }`
   * `lightraild` maintains a read-only bare object cache in `/var/lib/lightrail/mirrors/<repo-hash>.git`, runs `git fetch --no-tags <repo_url> <commit_sha>` (transferring only delta-compressed changed git objects over LAN in milliseconds), and materializes `/var/lib/lightrail/runs/<run_id>/work/` by extracting the tree **without mounting or exposing `.git` inside the sandbox**.
   * No GitHub credentials, SSH keys, branch names, or push permissions exist on `lenovo-llm`.
2. **`cas_manifest` / `archive` *(Zero-Git LAN Upload for Any Client)***:
   * Content-Addressed Storage (`/var/lib/lightrail/cas/<blake3_prefix>/<blake3>`).
   * Client POSTs `[{path, blake3, size, mode}]` to `POST /v1/cas/missing`; `lightraild` returns only unknown hashes. Client uploads missing blobs (or a single `tar.zst` for small workspaces), and `lightraild` hardlinks/copies the tree into `/var/lib/lightrail/runs/<run_id>/work/` in `<50 ms`.
3. **`local_path` *(On-Box Self-Tests & Evals)***:
   * Clones a local directory on `lenovo-llm` via Copy-on-Write (`cp --reflink=auto` or Linux `overlayfs` upperdir) into `/var/lib/lightrail/runs/<run_id>/work/`.
4. **`inline` *(Text-In / Text-Out Ephemeral Scratchpad Mode)***:
   * Payload: `{ "type": "inline", "files": { "snippet.go": "..." } }` **or** raw prompt text containing fenced code blocks (or a pure generation prompt with no input files).
   * Pre-engine ingestion automatically extracts fenced code blocks (inferring filenames/extensions such as `input.go`, `input.py`, or caller-named virtual files) and writes them to `/var/lib/lightrail/runs/<run_id>/work/` (initializing an ephemeral `go.mod` if `.go` files lack one so `go vet` / `go test` work out of the box).
   * The engine runs the **exact same** `tree-sitter`, Living Capability Bank, and sandboxed test/lint verification loop on those ephemeral files, then packages the resulting files + explanation directly back into a single text/JSON reply (`response_text` + `inline_files` map on `RunReceipt`, and optionally via `model: "lightrail-coder-verified"` on `/v1/chat/completions`).

### 2.3 Copy-on-Write Checkpoints, Scope Policy & Artifact Extraction
* **Baseline Manifest**: On workspace materialization, `lightraild` computes a fast `BLAKE3` manifest of every file (`rel_path -> blake3, size, mode`).
* **Pre-Mutation CoW Backup**: Before any tool mutates or deletes `rel_path` within an attempt, `workspace.StageWrite()` copies the pre-attempt bytes into `/var/lib/lightrail/runs/<run_id>/snapshots/<attempt_id>/`.
  * `Rollback(attempt_id)` restores exact baseline or prior-attempt file states in `<2 ms`.
* **File Scope Enforcement (`file_scope_policy`: `off | warn | strict`)**:
  * Matches `ptm`'s task contract: when `strict`, edits outside declared `file_refs` (glob/directory/file patterns) are rejected before touching disk unless an explicit escalation flag is recorded.
* **Run Output Artifact**:
  * Produces a standard **Unified Diff Patch** (`git diff`-compatible unified format generated purely in Go from baseline vs. final workspace), a manifest of `{created, modified, deleted}` paths with `BLAKE3` digests, and a `tar.zst` bundle of changed files fetchable via `GET /v1/runs/{id}/artifacts`.

---

## 3. Repository & Go Module Layout

```text
lightrail/
├── go.mod                              # module github.com/coltonBelfils/lightrail
├── cmd/
│   ├── lightraild/main.go              # On-box daemon (HTTP/SSE + MCP + OpenAI proxy + llama supervisor)
│   └── lr/main.go                      # CLI client (run, bank, model onboard/tune/eval, status)
├── configs/
│   ├── lightrail.example.toml          # Daemon, RAM guard, sandbox, and llama-server config
│   └── toolchains.toml                 # Declarative Tier-2 language adapters (Go, Python, Rust, TS, C...)
├── internal/
│   ├── api/                            # Canonical types: TaskPacket, RunReceipt, BankEntry, Event
│   ├── server/
│   │   ├── http.go                     # Mux mounting /v1/*, /mcp, /v1/chat/completions
│   │   ├── runs_handler.go             # POST /v1/runs, SSE stream, patch/artifact download, cancel
│   │   ├── ptm_worker.go               # Native ptm worker_mcp client adapter (/mcp?worker=KEY)
│   │   ├── mcp_server.go               # Streamable HTTP MCP server (dispatch + Bank + CodeIntel tools)
│   │   └── openai_proxy.go             # Augmented /v1/chat/completions (lightrail-coder, -plan, -fast)
│   ├── llama/
│   │   ├── supervisor.go               # Process lifecycle, /health, MemAvailable & thermal guards
│   │   ├── client.go                   # Direct llama-server /completion, /tokenize, /slots save/restore
│   │   ├── grammar.go                  # Phase-specific GBNF / JSON-Schema builders
│   │   └── thinkcap.go                 # Streaming reasoning-token budget interceptor
│   ├── tuner/
│   │   ├── onboard.go                  # Model profiler: max safe ctx, template/think tags, eval score
│   │   └── autotune.go                 # Matrix bench: threads (-t/-tb), KV quant, lookup/draft spec
│   ├── workspace/
│   │   ├── manager.go                  # git_ref mirror, CAS blob store, local_path CoW staging
│   │   ├── snapshot.go                 # Fast checkpoint/rollback & pure-Go unified diff generator
│   │   └── scope.go                    # file_refs & file_scope_policy enforcement
│   ├── sandbox/
│   │   └── bwrap.go                    # bubblewrap + systemd/cgroup v2 MemoryMax/CPU/no-net runner
│   ├── codeintel/
│   │   ├── tier0_text.go               # ripgrep JSON wrapper, block slicer, anchor search_replace
│   │   ├── tier1_treesitter.go         # go-tree-sitter universal AST symbol graph & <5ms syntax gate
│   │   └── tier2_toolchain.go          # Declarative toolchains.toml runner (gofmt/vet/doc, ruff/pydoc)
│   ├── memory/
│   │   ├── arena.go                    # 5-Zone byte-locked KV prompt composer
│   │   ├── registers.go                # Zone 2 explicit working-memory slots
│   │   ├── frames.go                   # push_focus / pop_focus stack backed by NVMe KV-slot files
│   │   └── ledger.go                   # Episodic attempt log & normalized-AST oscillation detector
│   ├── bank/
│   │   ├── store.go                    # SQLite FTS5 + filesystem payload store (4 modes)
│   │   ├── runner.go                   # Sandboxed execution of inspect & transform tools + ast-grep
│   │   ├── harvester.go                # Post-run scratch script & recurring-pattern staging extractor
│   │   └── scoring.go                  # Wilson-score ranking, token-savings telemetry & auto-quarantine
│   ├── verify/
│   │   ├── pipeline.go                 # Tier-1 syntax -> Tier-2 fast check -> Task verify_cmds
│   │   └── compress.go                 # Raw compiler/test output -> <200-token Structured Failure Card
│   ├── engine/
│   │   └── statemachine.go             # ORIENT -> PLAN -> ACT -> VERIFY -> DECIDE bounded loop
│   └── store/
│       ├── sqlite.go                   # Single WAL SQLite connection pool (pragma mmap_size capped)
│       └── migrations/001_init.sql     # Full relational + FTS5 schema
├── seed_bank/                          # Built-in day-1 verified Go, Python & universal bank entries
└── evals/                              # Deterministic Go + Python harness benchmark tasks
```

---

## 4. Inference Layer, Auto-Tuner & 16 GB Sparse MoE Strategy (`internal/llama`, `internal/tuner`)

### 4.1 Direct `llama-server` Control
`lightraild` spawns and supervises `llama-server` directly on `127.0.0.1:8081` (replacing Ollama for LightRail workloads) to unlock four capabilities required on 16 GB CPU hardware:
1. **Quantized KV Cache (`--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on`)**: Halves KV RAM footprint with negligible coding perplexity impact, expanding safe context from `8,192` to **`16,384–24,576`** inside 15 GiB RAM.
2. **Single Dedicated Slot (`--parallel 1 --slot-save-path /var/lib/lightrail/kv_slots`)**: Dedicates 100% of KV memory to the active coding run and enables `POST /slots/0?action=save` and `action=restore` to persist prefilled KV tensors to NVMe SSD (`~150–400 ms` load vs. minutes of CPU prefill).
3. **Lossless Prompt-Lookup Speculative Decoding (`--lookup-cache-dynamic /var/lib/lightrail/kv_slots/lookup.bin --draft-max 8 --draft-min 2`)**: Uses `llama.cpp` n-gram prompt/code lookup to draft 2–8 tokens from existing identifiers/lines and verify them in a single batched forward pass (**0 MB extra model RAM, 100% mathematically identical output distribution, 1.4x–2.2x faster code edits**).
4. **Raw Token & Grammar Control (`/completion` endpoint with `cache_prompt: true` and `grammar`)**: Avoids chat-wrapper prompt mutation so Zones 0–3 remain byte-identical across turns.

### 4.2 Staged 16 GB Model Matrix on `lenovo-llm` (`/var/lib/lightrail/models/`)
On CPU DDR4-2400 (`~38.4 GB/s` theoretical peak), **total GGUF size** must stay `<= 13.5 GB` (to leave `>= 1.5–2.5 GiB` for OS + KV cache + test subprocesses), while **active parameters per token** dictate `tok/s`. The following GGUFs are pre-staged and SHA-256 verified in `/var/lib/lightrail/models/` on `lenovo-llm` (alongside Ollama's `gpt-oss:20b` and `qwen3.5:9b`) for `lr model onboard` head-to-head benchmarking:

| Staged GGUF File (`/var/lib/lightrail/models/`) | Architecture (Total / Active) | Exact Disk Size | Safe `q8_0` Context on 15 GiB | Expected Tuned CPU Speed | Trade-offs & Benchmark Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpt-oss:20b`** *(Ollama blob / GGUF baseline)* | MoE (`20.9B` / **`3.6B` active**) | `~13.0 GiB` (`MXFP4`) | `12,288 – 16,384` | `~6–10 tok/s` (w/ lookup & `-t 4`) | Strong reasoning baseline; **requires LightRail's Think-Cap** so chain-of-thought doesn't exhaust output tokens. |
| **`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`** | MoE (`15.7B` / **`2.4B` active**) | `9.65 GiB` | `16,384 – 24,576` | `~8–15 tok/s` | Fastest active-param footprint (`2.4B`), full 4-bit precision, leaves **5.35 GiB RAM** free for huge context + draft model pairing. |
| **`Ling-Coder-lite.i1-Q4_K_M.gguf`** | MoE (`16.8B` / **`2.75B` active**) | `10.41 GiB` | `16,384 – 24,576` | `~8–14 tok/s` | Imatrix-calibrated 4-bit code-specialized MoE designed for sub-3B-active high-throughput coding (`~4.6 GiB` RAM headroom). |
| **`gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`** | MoE (`26B` / **`4.0B` active**) | `12.66 GiB` | `12,288 – 16,384` | `~5–9 tok/s` | Google Gemma 4 MoE in Unsloth Dynamic 4-bit—fits under 13 GiB at 4-bit precision. |
| **`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`** | MoE (`30.5B` / **`3.3B` active**) | `12.86 GiB` | `12,288` | `~6–11 tok/s` | Non-thinking agentic coder (`0` wasted `<think>` tokens) in Unsloth Dynamic 3-bit XL (higher-precision router/attention tensors). |
| **`GLM-4.7-Flash-UD-Q3_K_XL.gguf`** | MoE (`30B` / **`3.0B` active**) | `12.84 GiB` | `12,288` | `~6–11 tok/s` | High SWE-bench tool-use MoE at `3.0B` active params in Unsloth Dynamic `UD-Q3_K_XL`. |
| **`Devstral-Small-2-24B-Instruct-2512-IQ4_XS.gguf`** | Dense (`24B` / `24B` active) | `11.90 GiB` | `12,288 – 16,384` | `~2–4 tok/s` | Dense SWE-bench agentic coding control: slower CPU `tok/s`, tests whether 24B dense accuracy beats sparse MoEs on hard overnight tasks. |
| **`qwen2.5-coder-0.5b-instruct-q8_0.gguf`** | Dense Draft (`0.5B` `Q8_0`) | `0.63 GiB` | *(Paired via `--model-draft`)* | *1.3x–1.8x boost* | Tiny neural speculative draft coder paired with compatible Qwen/dense targets when `>= 1 GiB` extra RAM headroom is free. |

### 4.3 Automated Hardware & Model Onboarding (`lr model onboard` / `lr model tune`)
1. **RAM Ceiling Probe**: Reads `/proc/meminfo`, reserves `1,536 MiB` (`OS + LightRail + Sandbox`), calculates maximum safe `-c <ctx_size>` for the GGUF at `q8_0` KV cache, and verifies zero swap activity (`pswpin/pswpout == 0`).
2. **Throughput Matrix Search (`autotune.go`)**: Runs a fixed 512-token code prefill + 256-token Go/Python edit generation across:
   * Generation threads `-t ∈ {4, 5, 6, 8}` (4 physical cores vs. 8 SMT threads on `i7-8550U`).
   * Batch prefill threads `-tb ∈ {6, 8}`.
   * Speculative mode `∈ {none, lookup(draft_max=4), lookup(draft_max=8), draft_model_if_fits}`.
3. **Capability & Profile Registration**: Detects reasoning tag format (`<think>...</think>`, `<|channel|>thought...`, or non-thinking), tests GBNF grammar adherence, runs the `evals/` Go + Python benchmark suite, and stores the winning `ModelProfile` row in SQLite. Switching models in the future is a single `lr model activate <id>`.

### 4.4 Streaming Think-Cap Governor (`thinkcap.go`)
To eliminate runaway thinking timeouts (`done=length`):
* Each execution phase specifies `MaxThinkTokens` (`ORIENT: 0`, `PLAN: 1000`, `ACT: 250`, `DIAGNOSE: 900`).
* `client.go` streams raw tokens and counts tokens emitted inside the model's thinking channel.
* If `think_tokens >= MaxThinkTokens`:
  1. `lightraild` immediately aborts the HTTP generation stream.
  2. Appends `\n[Budget reached: commit to concrete action now.]` + the closing think delimiter (`</think>\n`).
  3. Re-invokes `/completion` (`cache_prompt: true` -> **0ms instant KV prefix hit!**) with the **strict GBNF Action Grammar** active, guaranteeing an immediate valid tool call within `<150` tokens.

---

## 5. Artificial Context Expansion: Memory Data Structures (`internal/memory`)

### 5.1 The 5-Zone Byte-Locked KV Prompt Arena (`arena.go`)
Every prompt sent to `llama-server` is assembled deterministically from five ordered byte zones:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ ZONE 0: IMMUTABLE KERNEL (~500 tok)                                        │
│ • Concise coding discipline rules & JSON action envelope syntax            │
│ • Byte-identical across EVERY run and EVERY turn                           │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 1: TASK FRAME & REPO SKELETON (~900–1,400 tok)                        │
│ • Task spec, acceptance_criteria, verify_cmds, file_refs, scope policy     │
│ • Scoped project notes (from ptm_note or local repo_facts)                 │
│ • PageRank-weighted AST Repo Outline biased toward file_refs               │
│ • Byte-identical for the entire duration of the run                        │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 2: EXPLICIT WORKING-MEMORY REGISTERS (~800–1,200 tok)                 │
│ • 4 named slots mutated ONLY when model calls `mem_write`:                 │
│   1. `plan` (current hypothesis & step checklist)                          │
│   2. `interfaces` (pinned exact signatures/types discovered across files)  │
│   3. `invariants` (repo conventions & constraints discovered)              │
│   4. `graveyard` (auto-maintained 1-line digest of failed attempts!)       │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 3: CONTEXTUAL CAPABILITY BANK (~400–600 tok)                          │
│ • Top matching `inspect` / `transform` / `snippet` tool signatures         │
│ • Auto-triggered passive `card` entries for currently active files/errors  │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 4: ROLLING TURN RING BUFFER (~3,500–8,000 tok depending on model ctx) │
│ • Full detail for last K=3 (Action, Observation) pairs                     │
│ • Turns older than K collapse to 1-line tombstones (`[Turn 2] read Foo...`)│
│   while full outputs remain queryable in SQLite `turn_archive`             │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 5: GENERATION HEADROOM (>= 2,048 tok reserved)                        │
│ • Phase-capped <think> + GBNF-constrained single/batched tool action       │
└────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 Call-Stack Focus Frames (`push_focus` / `pop_focus` in `frames.go`)
Gives an 8k–16k local model effectively unlimited investigation depth:
* **`push_focus(goal, max_turns=5)`**:
  1. Persists parent Zone 2–4 state to SQLite `run_frames` (`depth = d`) and saves `llama-server` slot 0 to `/var/lib/lightrail/kv_slots/<run_id>_frame_<d>.bin`.
  2. Clears Zone 4 and sets child goal (`depth = d + 1`, max stack depth `3`, read/inspect tools only unless `allow_edits=true`).
* **`pop_focus(summary, pin_to_interfaces?)`**:
  1. Restores `/var/lib/lightrail/kv_slots/<run_id>_frame_<d>.bin` into `llama-server` slot 0.
  2. Optionally appends discovered signatures into Zone 2 `interfaces` and injects a single compact observation: `[Focus Result: <goal>] -> <summary>` (`<= 150 tokens`).

### 5.3 Episodic Attempt Ledger & AST Cycle Breaker (`ledger.go`)
* On every `VERIFY` transition, LightRail computes `ast_state_hash = BLAKE3(sorted(rel_path + normalized_ast_tokens))` across all modified files and inserts a row into `episodic_attempts(run_id, attempt_no, hypothesis, ast_state_hash, touched_symbols, exit_code, error_fingerprint, summary)`.
* **Hard Anti-Loop Rule**:
  * If `ast_state_hash` equals *any* previously failed `ast_state_hash` in the same run, LightRail flags an **Oscillation Fault**, automatically updates Zone 2 `graveyard`, forces transition back to `PLAN`, and forbids repeating edits to the exact same symbol without either running an `inspect` tool or changing the `plan` register.
  * After `MaxFailedHypotheses` (default `3` distinct failed hypotheses, or `MaxVerifyAttempts = 6`), LightRail halts cleanly and emits an `ESCALATE` receipt with the structured `graveyard` + minimal failing output.

---

## 6. Three-Tier Language-Agnostic Code Intelligence (`internal/codeintel`)

LightRail is never locked to a fixed language list. Every code read, search, edit, and verification request resolves through the highest available tier for each file extension:

### 6.1 Tier 0 — Universal Text & Structural Layer (Every File Type)
* **`search_text(pattern, path_glob?, context_lines=2)`**: Wraps `ripgrep --json`, returning ranked matches capped at `150 lines` with exact file/line pointers.
* **`read_span(path, start_line, end_line)`**: Capped at `160 lines` per call to prevent context flooding; auto-annotates indentation/brace depth boundaries.
* **`edit_replace(path, old_block, new_block)`**: Requires `old_block` to match **uniquely** once in `path` (with whitespace-normalized fallback diagnostics if indentation drifted).

### 6.2 Tier 1 — Universal `tree-sitter` AST Graph (40+ Languages In-Process)
Uses `go-tree-sitter` compiled grammars (shipping Go, Python, Rust, TypeScript/JS, C/C++, Bash, SQL, TOML/YAML/JSON, HTML/CSS, Java, Zig, Ruby out of the box; extensible with any grammar `.so`):
* **Content-Addressed Symbol Cache**: Keyed in SQLite by `BLAKE3(file_bytes)` -> `ast_blobs` & `ast_symbols(blob_hash, symbol_path, kind, signature, doc_head, start_line, end_line, start_byte, end_byte, refs_json)`. Re-indexing unchanged files across runs costs **`0 ms`**.
* **AST Tools Exposed to the Model**:
  * `code_outline(path)` -> Compact tree of package/imports/types/functions/methods with signatures and line spans (`~85–92%` fewer tokens than reading the whole file).
  * `code_read_symbol(path, symbol_path)` -> Exact source + leading doc comment of `Server.handleRun` or `TTLLRUCache.put`.
  * `code_find_refs(symbol_name)` -> Combines `tree-sitter` identifier spans across workspace files to distinguish definitions, calls, and imports (no heavy LSP daemon needed).
  * `code_replace_symbol(path, symbol_path, new_source)` & `code_insert_after(path, anchor_symbol, new_source)` -> Byte-exact AST node replacement!
* **`<5 ms` Pre-Write Syntax Gate**: Before *any* edit (`edit_replace`, `code_replace_symbol`, `snippet`, or `transform`) commits to the workspace, `tree-sitter` parses the candidate buffer in memory. If `root.HasError()` introduces new `ERROR`/`MISSING` AST nodes, the edit is **rejected immediately** with the exact 5-line caret snippet and zero wasted test runs.

### 6.3 Tier 2 — Declarative Toolchain Adapters (`configs/toolchains.toml`)
Zero idle RAM; invokes fast native CLI tools inside the sandbox after syntax check passes and exposes stdlib/dependency documentation lookup:

```toml
[languages.go]
extensions = [".go"]
detect_roots = ["go.mod"]
format_check = ["gofmt", "-e", "{file}"]
auto_format  = ["gofmt", "-w", "{file}"]
fast_lint    = ["go", "vet", "{pkg_dir}"]
targeted_test = ["go", "test", "-count=1", "-timeout=30s", "-run", "{test_regex}", "{pkg_dir}"]
doc_lookup   = ["go", "doc", "{query}"]

[languages.python]
extensions = [".py", ".pyi"]
detect_roots = ["pyproject.toml", "setup.py", "requirements.txt"]
format_check = ["python3", "-m", "py_compile", "{file}"]
fast_lint    = ["ruff", "check", "--output-format=concise", "{file}"]
targeted_test = ["pytest", "-q", "-x", "--tb=short", "-k", "{test_filter}", "{test_target}"]
doc_lookup   = ["python3", "-m", "pydoc", "{query}"]

# Drop in [languages.rust], [languages.typescript], [languages.c], etc. with zero Go recompilation.
```

* **`code_doc(lang, query)` Tool**: Lets the 20B model look up exact `go doc net/http.Server` or `pydoc collections.OrderedDict` / installed dependency signatures in `40 ms` instead of hallucinating API methods.

---

## 7. The Living Capability Bank (`internal/bank`)

The Living Capability Bank serves **both** as **cognitive prosthetics during reasoning/investigation (`inspect`)** and as **high-accuracy token compression during code modification (`transform`, `snippet`, `card`)**.

### 7.1 The Four Unified Bank Modes

| Mode | Allowed Phases | Mutates Files? | Execution Mechanism | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`inspect`** | `PLAN`, `DIAGNOSE` | **No** *(read-only bwrap)* | Executable program/script (Go binary, Python, POSIX sh, or `ast-grep` scan) taking JSON stdin -> structured Markdown/JSON stdout (`<= 300 tok`). | Offloads multi-file tracing, interface matrix checks, schema comparisons, micro-fuzzing, and empirical hypothesis probes from neural `<think>` tokens into exact code execution. |
| **`transform`** | `ACT` | **Yes** *(CoW snapshotted)* | Parameterized `ast-grep` YAML rewrite rule OR executable codemod (Go `go/ast`, Python `LibCST`/AST, sh) taking JSON args. | Performs structural or multi-site refactoring in milliseconds from a 20-token tool call with 0% typo rate. |
| **`snippet`** | `ACT` | **Yes** *(or returns buffer)* | Verified, lint-clean Go `text/template` code blueprint with typed parameters + target symbol insertion anchor. | Expands 50–250 lines of idiomatic, pre-tested architecture (worker pools, caches, HTTP test harnesses) from a 20-token call. |
| **`card`** | *Passive (All)* | **No** | `<= 120`-token Markdown rule/idiom auto-injected into Zone 3 when active files/imports/errors match `triggers`. | Eliminates recurring model pitfalls and enforces repo idioms without requiring the model to search. |

### 7.2 Standard On-Disk Entry Package Format
Every bank entry lives in `/var/lib/lightrail/bank/{verified,staging,quarantine}/<entry_id>/`:

```toml
# manifest.toml
id = "go_interface_matrix"
version = 2
mode = "inspect"                    # "inspect" | "transform" | "snippet" | "card"
languages = ["go"]                  # or ["*"] for universal
title = "Check which structs satisfy or miss methods of a Go interface"
summary = "Given an interface name, scans workspace AST/types and reports implementing structs and missing methods."
author_source = "manual_cloud"      # "manual_cloud" | "seed" | "local_harvested"

[args_schema]                       # Strict JSON Schema validated before invocation
interface_name = { type = "string", required = true, description = "Target Go interface identifier" }
pkg_glob       = { type = "string", default = "./..." }

[triggers]                          # Used for Zone 3 auto-surfacing & FTS5 boosting
extensions = [".go"]
imports = []
keywords = ["interface", "implement", "satisfy", "missing method", "mock"]
error_regex = "does not implement .* \\(missing .* method\\)"

[entrypoint]
runner = "python3"                  # "binary" | "python3" | "sh" | "ast-grep" | "template" | "markdown"
file = "run.py"
timeout_ms = 5000

[verification]
test_cmd = ["python3", "self_test.py"]
```

### 7.3 Retrieval, Telemetry & Self-Cleaning Lifecycle
1. **Zero-RAM Hybrid Ranking**:
   * SQLite FTS5 (`bm25(bank_fts, 5.0, 2.0, 3.0)`) indexes `(title, summary, keywords, imports)` filtered by active workspace languages.
   * Final rank score: $\text{Score} = \text{BM25} \times (0.5 + \text{WilsonLowerBound}(\text{survivals}, \text{uses}))$.
   * Top-5 matching callable entries (`inspect`/`transform`/`snippet`) have their 1-line signatures auto-listed in Zone 3; `bank_search(query)` lets the model pull additional tools on demand.
2. **Manual / Cloud Curation Workflow (Your Primary Seeding Path)**:
   * Using `lr bank push ./dir` or MCP tool `bank_upsert` from T3 Code / Claude / Gemini on your Mac or Pi, you push new `inspect` analyzers, `transform` codemods, `snippet` blueprints, or `card` rules directly over the LAN.
   * `lightraild` immediately executes `[verification].test_cmd` inside an isolated `bubblewrap` container. Only entries passing self-test enter `verified/`.
3. **Local Post-Run Harvester (`harvester.go`)**:
   * During `PLAN`/`DIAGNOSE`, the model has a `/scratch` directory inside its sandbox where it may run short one-off Python/Go/shell diagnostic probes (`run_scratch_probe`).
   * When a run succeeds (`verify_passed = true`), `harvester.go` records any scratch probe that preceded the winning hypothesis into `bank/staging/` (visible via `GET /v1/bank/staging` and MCP `bank_list_staging`) so you—or a manual cloud session reviewing `staging/`—can polish and promote the best ones into permanent `inspect` tools with one command!
4. **Darwinian Telemetry & Auto-Quarantine (`scoring.go`)**:
   * Tracks `invocations`, `exec_errors`, `runs_used_in`, `runs_passed_with`, `lines_survived_in_final_diff`, and `est_tokens_saved`.
   * Any entry with `>= 5` uses and `< 35%` run pass rate (or broken `self_test` after toolchain updates) is automatically moved to `quarantine/` and flagged in `/v1/bank/stats`.

### 7.4 Day-1 Seed Bank (`seed_bank/`)
LightRail ships with 16 pre-verified starter entries across Go, Python, and Universal:
* **`inspect` (Reasoning Prosthetics)**:
  1. `go_interface_matrix` (structs vs. interface method satisfaction table)
  2. `go_error_flow_trace` (traces unwrapped/swallowed errors across a function call chain)
  3. `py_exception_and_none_flow` (traces nullable returns & uncaught exceptions in target symbol)
  4. `call_graph_slice` (universal `tree-sitter` N-hop caller/callee impact slice)
  5. `schema_struct_diff` (compares SQL/JSON/OpenAPI fields against Go structs or Python dataclasses/Pydantic)
  6. `hypothesis_micro_probe` (executes a bounded table of edge-case inputs against a pure Go/Python function and prints inputs -> outputs/panics)
* **`transform` (Deterministic Codemods)**:
  7. `go_wrap_bare_err_returns` (`ast-grep` / Go AST error-context wrapper)
  8. `go_thread_context_param` (threads `ctx context.Context` as first arg through target function + local callers)
  9. `go_scaffold_table_test` (generates idiomatic table-driven `*_test.go` skeleton for target symbol signatures)
  10. `py_scaffold_pytest_parametrize` (generates `pytest.mark.parametrize` suite for target function/class)
* **`snippet` (Verified Blueprints)**:
  11. `go_bounded_worker_pool` (`context.Context`-aware bounded worker pool + error collection)
  12. `go_httptest_json_harness` (`httptest.NewServer` + request/response assertion helper)
  13. `py_sqlite_wal_repo` (thread-safe `sqlite3` WAL connection context manager with busy timeout & tx rollback)
  14. `py_ttl_lru_cache` (`OrderedDict` + injectable monotonic clock TTL/LRU pattern)
* **`card` (Auto-Triggered Pitfall Cards)**:
  15. `go_concurrency_and_sql_pitfalls` (triggered by `sync`, `errgroup`, `database/sql`, or `-race` output)
  16. `py_mutable_defaults_and_clock_pitfalls` (triggered by `time`, `asyncio`, `dataclasses`)

---

## 8. The 5-Phase Bounded Execution State Machine (`internal/engine`)

Instead of giving a 20B local model 20 tools in an open-ended chat loop, LightRail enforces a strict phase state machine where each phase exposes **only 4–6 phase-relevant tools** via GBNF grammar constraints:

```text
  [TaskPacket]
       │
       ▼
 ┌───────────┐  (0 LLM tok: stage NVMe workspace, BLAKE3 AST scan,
 │ 1. ORIENT │   baseline verify_cmds run, populate Zones 0-3)
 └─────┬─────┘
       │
       ▼
 ┌───────────┐  ThinkCap: 1000 tok | Read-only sandbox
 │ 2. PLAN   │  Tools: code_outline, code_read_symbol, code_find_refs, search_text,
 └─────┬─────┘         code_doc, bank_search, run_inspect_tool, run_scratch_probe,
       │               push_focus, mem_write, commit_plan
       │ (calls `commit_plan(hypothesis, target_files, planned_edits)`)
       ▼
 ┌───────────┐  ThinkCap: 250 tok  | CoW checkpoint taken
 │ 3. ACT    │  Tools: code_replace_symbol, code_insert_after, edit_replace,
 └─────┬─────┘         create_file, delete_file, run_transform_tool, expand_snippet,
       │               rollback_attempt, ready_to_verify
       │ (every write passes <5ms tree-sitter syntax gate + file_scope_policy!)
       ▼
 ┌───────────┐  (0 LLM tok: auto-format/lint -> Tier-2 targeted test ->
 │ 4. VERIFY │   task verify_cmds -> <200-tok Diagnostic Card -> AST hash check)
 └─────┬─────┘
       │
       ▼
 ┌───────────┐
 │ 5. DECIDE ├──► [All verify_cmds == 0 & scope valid] ──► Harvest scratch, emit DONE Receipt
 └─────┬─────┘
       ├──► [Failed & retries < budget & new AST hash] ──► Append Failure Card;
       │      • minor syntax/test miss (attempt 1 on plan) -> loop to ACT
       │      • 2 failures on same hypothesis OR oscillation -> loop to PLAN (DIAGNOSE mode)
       └──► [3 failed hypotheses OR wall/turn cap hit] ──► Rollback dirty breakage (or keep
                                                           best partial diff), emit ESCALATE
```

### 8.1 Zero-Turn Output Compression (`internal/verify/compress.go`)
Raw compiler and test outputs regularly exceed 3,000 tokens of noise. `compress.go` deterministically distills `VERIFY` output to **`<= 200 tokens`**:
* Strips passing `[ PASS ]` lines, progress bars, download logs, and duplicate Go/Python traceback frames inside stdlib/site-packages.
* Extracts: `(1) failing command & exit code`, `(2) up to 3 primary compiler/assertion failure locations`, `(3) local variable diff if pytest/go-cmp`, and `(4) auto-extracted 7-line source window around the first error line`.

---

## 9. Sandbox, Hardware Watchdogs & Security (`internal/sandbox`, `internal/llama`)

1. **`bubblewrap` (`bwrap`) + Linux Cgroup v2 Sandbox**:
   * Every `inspect`, `transform`, `run_scratch_probe`, Tier-2 linter, and `verify_cmds` invocation executes inside an unprivileged user/PID/network namespace:
     * `--unshare-all` (network **disabled** during runs so tests cannot hit external hosts or cloud APIs).
     * Workspace mounted read-only during `PLAN`/`DIAGNOSE` (`inspect` tools physically cannot mutate code!), and read-write only during `ACT` (`transform`) and `VERIFY`.
     * Language caches (`/var/cache/lightrail/gocache`, `/var/cache/lightrail/gomodcache`, `/var/cache/lightrail/pip-wheelhouse`) bind-mounted read-only / ephemeral overlay so `go test` and `pytest` run offline at full speed.
     * Transient cgroup slice caps subprocesses to `MemoryMax=768M`, `TasksMax=128`, and per-command wall timeout (default `60s`), guaranteeing a runaway test or infinite fork loop can **never** OOM-kill `llama-server` or `lightraild`.
2. **Hardware Health Watchdog (`supervisor.go`)**:
   * Polls `/proc/meminfo` and `/sys/class/hwmon` every 2 seconds and between turns:
     * If `MemAvailable < 600 MiB`: blocks new subprocesses, trims SQLite page cache (`PRAGMA shrink_memory`), and if critically low (`< 300 MiB`), aborts the active subprocess cleanly before Linux OOM killer triggers.
     * If CPU package temperature exceeds `86°C` sustained for `> 30s`: inserts a `15s` inter-turn thermal cool-down pause until temp drops below `76°C`.

---

## 10. SQLite Exocortex Schema (`internal/store/migrations/001_init.sql`)

Single embedded SQLite database at `/var/lib/lightrail/state.db` (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA mmap_size=67108864;`):

```sql
CREATE TABLE model_profiles (
    id                TEXT PRIMARY KEY,
    gguf_path         TEXT NOT NULL,
    total_params_b    REAL,
    active_params_b   REAL,
    ctx_size          INTEGER NOT NULL,
    kv_type           TEXT NOT NULL DEFAULT 'q8_0',
    threads_gen       INTEGER NOT NULL,
    threads_batch     INTEGER NOT NULL,
    speculative_mode  TEXT NOT NULL, -- 'none' | 'lookup' | 'draft_model'
    draft_gguf_path   TEXT,
    draft_max         INTEGER NOT NULL DEFAULT 8,
    think_open_tag    TEXT,
    think_close_tag   TEXT,
    eval_pass_rate    REAL,
    avg_gen_tps       REAL,
    avg_prompt_tps    REAL,
    is_active         INTEGER NOT NULL DEFAULT 0,
    tuned_at          TEXT NOT NULL
);

CREATE TABLE ast_blobs (
    blake3            TEXT PRIMARY KEY,
    lang              TEXT NOT NULL,
    byte_size         INTEGER NOT NULL,
    outline_compact   TEXT NOT NULL,
    symbols_json      TEXT NOT NULL, -- []SymbolNode
    imports_json      TEXT NOT NULL,
    indexed_at        TEXT NOT NULL
);

CREATE TABLE runs (
    id                TEXT PRIMARY KEY,
    external_task_key TEXT,          -- e.g. 'PTM-142'
    status            TEXT NOT NULL, -- 'queued'|'running'|'done'|'escalated'|'failed'|'canceled'
    phase             TEXT NOT NULL,
    spec_json         TEXT NOT NULL, -- Full TaskPacket
    model_id          TEXT NOT NULL,
    turns_used        INTEGER NOT NULL DEFAULT 0,
    verify_attempts   INTEGER NOT NULL DEFAULT 0,
    verify_passed     INTEGER NOT NULL DEFAULT 0,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    cached_tokens     INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    think_tokens      INTEGER NOT NULL DEFAULT 0,
    tokens_saved_est  INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL DEFAULT 0,
    escalation_reason TEXT,
    resolution_report TEXT,
    unified_diff      TEXT,
    changed_files_json TEXT,
    created_at        TEXT NOT NULL,
    finished_at       TEXT
);

CREATE TABLE episodic_attempts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt_no        INTEGER NOT NULL,
    hypothesis        TEXT NOT NULL,
    ast_state_hash    TEXT NOT NULL,
    touched_files     TEXT NOT NULL,
    exit_code         INTEGER NOT NULL,
    error_fingerprint TEXT,
    diagnostic_card   TEXT NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE bank_entries (
    id                TEXT PRIMARY KEY,
    version           INTEGER NOT NULL DEFAULT 1,
    state             TEXT NOT NULL, -- 'verified' | 'staging' | 'quarantine'
    mode              TEXT NOT NULL, -- 'inspect' | 'transform' | 'snippet' | 'card'
    languages_csv     TEXT NOT NULL,
    title             TEXT NOT NULL,
    summary           TEXT NOT NULL,
    manifest_toml     TEXT NOT NULL,
    dir_path          TEXT NOT NULL,
    invocations       INTEGER NOT NULL DEFAULT 0,
    runs_used         INTEGER NOT NULL DEFAULT 0,
    runs_passed       INTEGER NOT NULL DEFAULT 0,
    survivals         INTEGER NOT NULL DEFAULT 0,
    tokens_saved_est  INTEGER NOT NULL DEFAULT 0,
    updated_at        TEXT NOT NULL
);

CREATE VIRTUAL TABLE bank_fts USING fts5(
    id UNINDEXED,
    title,
    summary,
    keywords_and_imports,
    tokenize = 'porter unicode61'
);
```

---

## 11. The Three LAN Network Surfaces (`internal/server`)

All three surfaces are served concurrently by `lightraild` over a single authenticated HTTP listener (default `:8420` bound to Tailscale / LAN interface with `Authorization: Bearer <LIGHTRAIL_TOKEN>`).

### 11.1 Surface 1 — Task Execution, CAS & Bank REST API (`/v1/*`)

#### `POST /v1/runs` — Submit Autonomous Coding Task
```json
{
  "external_task_key": "PTM-142",
  "workspace": {
    "type": "git_ref",
    "repo_url": "http://pi.lan:9418/my-service.git",
    "commit_sha": "7c9f2a1b4e8d..."
  },
  "spec": {
    "title": "Add context cancellation and TTL eviction metrics to Cache",
    "description": "Detailed task requirements in Markdown...",
    "acceptance_criteria": "Cache.Get/Put record hits/misses/evictions; all unit & race tests pass.",
    "file_refs": ["internal/cache/cache.go", "internal/cache/cache_test.go"],
    "file_scope_policy": "strict",
    "verify_cmds": ["go test -race ./internal/cache/..."],
    "scoped_notes": [
      "Use atomic.Uint64 counters, not mutex-locked map counters, on the hot path."
    ]
  },
  "budget": {
    "max_turns": 24,
    "max_verify_attempts": 6,
    "max_wall_seconds": 1800
  }
}
```
* **Response (`202 Accepted`)**: `{ "run_id": "lr_01J...", "status": "queued", "events_url": "/v1/runs/lr_01J.../events" }`
* **Companion Endpoints**:
  * `GET /v1/runs/{id}` -> Full `RunReceipt` including `status` (`done` | `escalated` | `failed`), `resolution_report`, `changed_files`, `unified_diff`, and `ptm`-compatible `telemetry` (`input_tokens`, `cached_tokens`, `output_tokens`, `duration_ms`, `verify_attempts`, `verify_passed`, `escalated`, `escalation_reason`).
  * `GET /v1/runs/{id}/events` -> Server-Sent Events (SSE) live stream (`phase_change`, `think_cap_triggered`, `tool_call`, `bank_hit`, `verify_result`, `done`).
  * `GET /v1/runs/{id}/artifacts` -> Downloads `tar.zst` of modified/created files + `patch.diff`.
  * `POST /v1/runs/{id}/cancel` -> Cleanly aborts active turn/sandbox.
  * `POST /v1/runs/ptm-worker` -> Accepts `{ "mcp_url": "http://pi.lan/mcp?worker=PTM-142", "worker_token": "...", "workspace": {...} }`: LightRail connects directly to `ptm` Worker Mode, calls `ptm_task`, executes the full harness loop locally, calls `ptm_finish` (`done` or `escalate` with `evidence`), and returns the artifact bundle to the Pi dispatcher.
  * `POST /v1/cas/missing` & `PUT /v1/cas/blobs/{blake3}` -> Content-addressed workspace upload.
  * `GET/POST /v1/bank/entries`, `GET /v1/bank/staging`, `POST /v1/bank/entries/{id}/promote`, `GET /v1/bank/stats` -> Full Bank management & telemetry over REST.
  * `GET /v1/health` -> Live RAM (`MemAvailable`), CPU temp, active model ID, KV slot cache stats, queue depth.

### 11.2 Surface 2 — Streamable HTTP MCP Server (`POST /mcp`)
Allows T3 Code, Claude Code, `ptm`, or manual sessions on your Mac/Pi to interact with LightRail as an MCP server exposing two tool groups:
1. **Execution & Code Intelligence Tools**:
   * `lightrail_run_submit`, `lightrail_run_status`, `lightrail_run_result`, `lightrail_run_cancel`
   * `lightrail_health`
2. **Living Capability Bank Curation Tools (For Manual + Cloud-Model Library Filling)**:
   * `bank_search { query, mode?, language?, state? }`
   * `bank_get { id }` (reads full manifest, code, self-test, and win-rate telemetry)
   * `bank_upsert { id, manifest_toml, files: { "run.py": "...", "self_test.py": "..." } }` -> Runs sandboxed `self_test` on `lenovo-llm` immediately and reports pass/fail!
   * `bank_list_staging {}` -> Lists diagnostic probes & patterns harvested from overnight runs waiting for curation/promotion.
   * `bank_promote { id }` / `bank_quarantine { id, reason }`

### 11.3 Surface 3 — Augmented OpenAI-Compatible Proxy (`POST /v1/chat/completions`)
Exposes virtual model IDs to any standard OpenAI-compatible LAN client without exposing raw unguarded `llama-server`:
* `model: "lightrail-coder"` -> Single-pass augmented completion: applies tuned Think-Cap (`600 tok`), auto-injects matching passive `card` pitfalls detected from code blocks/imports in the user prompt, and leverages prompt-lookup speculative decoding.
* `model: "lightrail-coder-verified"` -> Text-in / text-out ephemeral workspace mode (`WorkspaceSource.type = "inline"`): materializes prompt code blocks (or newly generated files) onto NVMe scratch disk, runs `tree-sitter` + Tier-2 linters/self-tests + Capability Bank tools across multi-turn verification, and packages the verified code + concise summary back into a standard assistant text message.
* `model: "lightrail-fast"` -> Think-Cap `0 tok` (non-thinking instant direct code output) for quick autocomplete, commit messages, or transformations.
* `model: "lightrail-plan"` -> Think-Cap `1,500 tok` optimized for architectural decomposition and root-cause analysis.

---

## 12. Deployment Layout & Systemd Supervision on `lenovo-llm`

### 12.1 Filesystem Hierarchy
```text
/usr/local/bin/lightraild               # Go daemon binary
/usr/local/bin/lr                       # Local/remote CLI
/usr/local/bin/llama-server             # AVX2-compiled llama.cpp server binary
/usr/local/bin/sg                       # ast-grep binary
/etc/lightrail/lightrail.toml           # Host configuration & bearer token hash
/etc/lightrail/toolchains.toml          # Language adapters
/var/lib/lightrail/
├── state.db                            # SQLite WAL exocortex database
├── models/                             # GGUF model weights & optional 0.5B draft GGUF
├── kv_slots/                           # NVMe KV-cache slot snapshots & dynamic lookup cache
├── bank/{verified,staging,quarantine}/ # Living Capability Bank packages
├── mirrors/                            # Read-only bare git transport caches (from Pi)
├── cas/                                # BLAKE3 content-addressed file blobs
└── runs/<run_id>/{work,snapshots}/     # Ephemeral NVMe run workspaces (auto-pruned by TTL)
```

### 12.2 Systemd Unit (`/etc/systemd/system/lightraild.service`)
```ini
[Unit]
Description=LightRail Coding Harness & Exocortex Appliance
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
User=lightrail
Group=lightrail
Environment="GOMEMLIMIT=96MiB"
ExecStart=/usr/local/bin/lightraild --config /etc/lightrail/lightrail.toml
Restart=always
RestartSec=3s
WatchdogSec=30s
MemoryHigh=14600M
MemoryMax=15100M
OOMScoreAdjust=-200
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

---

## 13. Ordered Implementation Layers (Full Build Sequence on the Pi)

To build LightRail cleanly and completely the first time (each layer permanently tested before the next builds atop it):

1. **Layer 1 — Store, Config & Hardware Supervisor (`internal/store`, `internal/llama`, `internal/tuner`)**:
   * SQLite WAL migrations, `llama-server` process supervisor + health/RAM/thermal guards, raw `/completion` + `/slots` client, Streaming Think-Cap interceptor, GBNF builder, and `lr model onboard` / `lr model tune` (immediately benchmarking `gpt-oss-20b` vs. `DeepSeek-Coder-V2-Lite-Instruct` vs. `Ling-Coder-lite` on `lenovo-llm`).
2. **Layer 2 — Sandbox & Workspace Engine (`internal/sandbox`, `internal/workspace`)**:
   * `bubblewrap` + cgroup v2 runner (read-only vs. read-write modes, offline Go/Python caches), `git_ref` bare mirror fetcher (`.git`-stripped extraction), `BLAKE3` CAS store, CoW attempt snapshots/rollback, `file_scope_policy` validator, and pure-Go unified diff + artifact bundler.
3. **Layer 3 — 3-Tier Code Intelligence & Verification Compressor (`internal/codeintel`, `internal/verify`)**:
   * Tier-0 `ripgrep`/span/replace, Tier-1 `go-tree-sitter` `BLAKE3`-cached symbol graph & `<5 ms` syntax gate, Tier-2 `toolchains.toml` runner (`gofmt`/`go vet`/`go test`/`go doc` + `py_compile`/`ruff`/`pytest`/`pydoc`), and `<200-token` failure card compressor.
4. **Layer 4 — Artificial Context Memory & Living Capability Bank (`internal/memory`, `internal/bank`, `seed_bank/`)**:
   * 5-Zone byte-locked KV Arena composer, Zone 2 registers, `push_focus`/`pop_focus` NVMe KV-slot stack frames, AST-hash cycle breaker, 4-mode Bank store/FTS5/Wilson scorer, sandboxed `inspect`/`transform`/`ast-grep` runner, post-run scratch Harvester, and the 16-entry Go/Python/Universal `seed_bank`.
5. **Layer 5 — 5-Phase Bounded State Machine & Three LAN Surfaces (`internal/engine`, `internal/server`, `cmd/lr`, `evals/`)**:
   * Full `ORIENT -> PLAN -> ACT -> VERIFY -> DECIDE` loop, `/v1/runs` (+ SSE + `ptm-worker`), Streamable HTTP `/mcp` server, `/v1/chat/completions` proxy, `lr` CLI, systemd unit, and end-to-end `evals/` validation suite across Go and Python repositories.
