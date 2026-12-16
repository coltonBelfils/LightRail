# LightRail — Technical Architecture & Complete Specification

**Target Host:** `lenovo-llm` (Headless Debian 13, Intel Core i7-8550U 4C/8T AVX2, 16 GB DDR4-2400 / ~15.0 GiB usable RAM, NVMe SSD)  
**Implementation Language:** Go (1.23+, single daemon binary `lightraild` + CLI `lr`, `GOMEMLIMIT=64MiB`)  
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
   * Therefore, `lightraild` itself **must stay under `128 MiB` total RSS** (`GOMEMLIMIT=64MiB` for the Go heap; the rest covers SQLite and tree-sitter memory, which that limit does not control), never spawn persistent 500 MB Language Server (`gopls`/`pyright`) daemons, and quantize KV caches (`q8_0`) to fit **12,288–24,576 context tokens**, depending on the model (§4.2).
2. **CPU Memory-Bandwidth Physics (measured on gpt-oss:20b: ~17 tok/s prefill, ~5.3 tok/s generation)**:
   * An uncached 8,000-token prefill costs about 8 minutes. **Prompts are append-only between compactions (§5.1).**
   * Verbose uncontrolled `<think>` traces starve output token budgets. **Reasoning tokens must be phase-budgeted.**
   * Every 400-line boilerplate block or multi-file trace offloaded from neural token generation into a **deterministic Capability Bank script, `ast-grep` codemod, or blueprint** saves minutes of generation time and removes a source of errors.
3. **Strict Separation of Responsibilities (Pi vs. `lenovo-llm`)**:
   * **Raspberry Pi (Outer Layer / `ptm`)**: Owns canonical Git repositories, branch policy, commits, merges, PRs, GitHub/remote credentials, cross-project scheduling, and escalation routing. LightRail keeps only its own execution queue (§8.3).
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
   * Client POSTs `[{path, blake3, size, mode}]` to `POST /v1/cas/missing`; `lightraild` returns only unknown hashes. Client uploads missing blobs (or a single `tar.zst` for small workspaces), and `lightraild` **copies** the tree into `/var/lib/lightrail/runs/<run_id>/work/`. It never hardlinks: an in-place write through a hardlink would corrupt the stored blob.
3. **`local_path` *(On-Box Self-Tests & Evals)***:
   * Copies a local directory on `lenovo-llm` into `/var/lib/lightrail/runs/<run_id>/work/`.
4. **`inline` *(Text-In / Text-Out Ephemeral Scratchpad Mode)***:
   * Payload: `{ "type": "inline", "files": { "snippet.go": "..." } }` **or** raw prompt text containing fenced code blocks (or a pure generation prompt with no input files).
   * Pre-engine ingestion automatically extracts fenced code blocks (inferring filenames/extensions such as `input.go`, `input.py`, or caller-named virtual files) and writes them to `/var/lib/lightrail/runs/<run_id>/work/` (initializing an ephemeral `go.mod` if `.go` files lack one so `go vet` / `go test` work out of the box).
   * The engine runs the **exact same** `tree-sitter`, Living Capability Bank, and sandboxed test/lint verification loop on those ephemeral files, then packages the resulting files + explanation directly back into a single text/JSON reply (`response_text` + `inline_files` map on `RunReceipt`, and optionally via `model: "lightrail-coder-verified"` on `/v1/chat/completions`).

### 2.3 Checkpoints, Scope Policy & Artifact Extraction
* **Manifests**: A manifest lists every workspace file (`rel_path -> blake3, size, mode`). Build outputs and tool caches (`__pycache__`, `.pytest_cache`, adapter-declared paths) are excluded. The baseline manifest is taken at materialization, and every file it names is also in the CAS.
* **Checkpoints by Comparison, Not by Hook**: After every step that can write (`edit`, `bank_apply`, formatters, VERIFY), LightRail rescans the workspace, copies any new file contents into the CAS, and stores a new manifest. This catches files a codemod or test changed without declaring them. The rescan re-hashes only files whose size, mtime, ctime, or inode changed.
  * `Rollback(manifest)` restores any earlier checkpoint exactly, including deletions and newly created files.
  * The host filesystem is ext4, which has no reflinks, so all copies are real copies. CAS blobs are read-only and written by `write temp -> fsync -> rename`.
* **VERIFY Must Not Change Source**: Formatters run before VERIFY and their edits are kept. Files changed by the tests themselves are restored afterwards and reported in the receipt.
* **File Scope Enforcement (`file_scope_policy`: `off | warn | strict`)**:
  * Matches `ptm`'s task contract: when `strict`, edits outside declared `file_refs` (glob/directory/file patterns) are rejected before touching disk. Files changed outside scope by a `bank_apply` or formatter are detected by the rescan, and the whole step is rolled back.
* **Run Output Artifact**:
  * Produces a standard **Unified Diff Patch** (`git diff`-compatible unified format generated purely in Go from baseline vs. final workspace), a manifest of `{created, modified, deleted}` paths with `BLAKE3` digests, and a `tar.zst` bundle of changed files fetchable via `GET /v1/runs/{id}/artifacts`.

---

## 3. Repository & Go Module Layout

```text
lightrail/
├── go.mod                              # module github.com/coltonBelfils/lightrail
├── cmd/
│   ├── lightraild/main.go              # On-box daemon (HTTP/SSE + MCP + OpenAI proxy + dashboard)
│   └── lr/main.go                      # CLI client (run, watch, steer, queue, bank, model)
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
│   │   ├── openai_proxy.go             # Augmented /v1/chat/completions (lightrail-coder, -plan, -fast)
│   │   ├── guard.go                    # Bind check, Host/Origin check, allowed_source_hosts
│   │   └── dashboard/                  # Embedded static live dashboard (go:embed)
│   ├── llama/
│   │   ├── supervisor.go               # Process lifecycle, /health, MemAvailable & thermal guards
│   │   ├── client.go                   # Direct llama-server /completion, /tokenize, /slots save/restore
│   │   ├── grammar.go                  # Phase-specific GBNF / JSON-Schema builders
│   │   └── thinkcap.go                 # Per-phase native reasoning-budget request fields
│   ├── tuner/
│   │   ├── onboard.go                  # Model profiler: max safe ctx, template/think tags, eval score
│   │   └── autotune.go                 # Matrix bench: heat-soaked threads (-t/-tb) and --spec-type
│   ├── workspace/
│   │   ├── manager.go                  # git_ref mirror, CAS blob store, workspace staging
│   │   ├── snapshot.go                 # Manifest checkpoint/rollback & pure-Go unified diff
│   │   └── scope.go                    # file_scope_policy & test_edit_policy enforcement
│   ├── sandbox/
│   │   └── bwrap.go                    # bubblewrap profiles + delegated cgroup v2 limits
│   ├── codeintel/
│   │   ├── tier0_text.go               # ripgrep JSON wrapper, block slicer, anchor search_replace
│   │   ├── tier1_treesitter.go         # go-tree-sitter universal AST symbol graph & <5ms syntax gate
│   │   └── tier2_toolchain.go          # Declarative toolchains.toml runner (gofmt/vet/doc, ruff/pydoc)
│   ├── memory/
│   │   ├── arena.go                    # Append-only prompt composer & compaction
│   │   ├── registers.go                # Working-memory slots, appended on change
│   │   ├── frames.go                   # push_focus / pop_focus stack backed by NVMe KV-slot files
│   │   └── ledger.go                   # Episodic attempt log & normalized-AST oscillation detector
│   ├── bank/
│   │   ├── store.go                    # SQLite FTS5 + filesystem payload store (4 modes)
│   │   ├── runner.go                   # Sandboxed execution of inspect & transform tools + ast-grep
│   │   ├── harvester.go                # Post-run scratch script & recurring-pattern staging extractor
│   │   └── scoring.go                  # Wilson-score ranking, telemetry & fault quarantine
│   ├── verify/
│   │   ├── pipeline.go                 # Tier-1 syntax -> Tier-2 fast check -> Task verify_cmds
│   │   └── compress.go                 # Raw compiler/test output -> <200-token Structured Failure Card
│   ├── engine/
│   │   ├── statemachine.go             # ORIENT -> PLAN -> ACT -> VERIFY -> DECIDE -> REVIEW
│   │   ├── queue.go                    # Priority queue & steering messages
│   │   └── recovery.go                 # Turn journal replay, outbox delivery
│   └── store/
│       ├── sqlite.go                   # Single WAL SQLite connection pool (WAL, synchronous=FULL)
│       └── migrations/001_init.sql     # Full relational + FTS5 schema
├── seed_bank/                          # Built-in day-1 verified Go, Python & universal bank entries
└── evals/                              # Deterministic Go + Python harness benchmark tasks
```

---

## 4. Inference Layer, Auto-Tuner & 16 GB Sparse MoE Strategy (`internal/llama`, `internal/tuner`)

### 4.1 Direct `llama-server` Control
`lightraild` spawns and supervises `llama-server` on `127.0.0.1:8081`, replacing Ollama for LightRail workloads. **The llama.cpp build is pinned by commit** because its flags change often. Flags and request fields in this section were checked against master at `e14727229fb6b5abacc03f2e4d77e02a3f30b861` (2026-12-16). Moving the pin requires re-running the Layer 0 spike (§13).

```text
llama-server --host 127.0.0.1 --port 8081 -m <gguf> -c <ctx> -t <gen> -tb <batch>
  --parallel 1
  --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on
  --cache-ram 0                      # default is up to 8192 MiB of extra host RAM
  --ctx-checkpoints 2                # default is 32; costs RAM on sliding-window models
  --slot-save-path /var/lib/lightrail/kv_slots
  --spec-type <none|ngram-cache|ngram-simple|ngram-mod|draft-simple>   # chosen by autotune
```

1. **Quantized KV cache (`q8_0`)**: roughly halves KV RAM compared with `f16`. Coding quality at `q8_0` is checked by `evals/`, not assumed.
2. **Single slot**: all KV memory serves the active run. `POST /slots/0?action=save` and `action=restore` persist prefilled KV state to NVMe, which replaces minutes of CPU prefill.
3. **Speculative decoding**: n-gram modes draft from text already in context and need no second model. Speculation is **off unless `--spec-type` is set**; passing a lookup-cache file alone does nothing, and the old `--draft-max` / `--draft-min` flags now abort startup. No speedup is assumed. Autotune enables a mode only if it beats `none` on this host.
4. **Raw `/completion`** with `cache_prompt: true`, `grammar`, and the reasoning-budget fields (§4.4). LightRail renders each model's chat template itself so that the prompt is a strict byte-for-byte extension of the previous one (§5.1).

### 4.2 Staged 16 GB Model Matrix on `lenovo-llm` (`/var/lib/lightrail/models/`)
Memory bandwidth (DDR4-2400 dual channel, `~38.4 GB/s` theoretical peak) bounds `tok/s` through active parameters per token. **RAM fit is decided by measurement, not by GGUF size alone:**

```text
weights + KV(ctx) + compute buffers  <=  MemTotal (15,745 MiB) - 1,536 MiB reserve
                                         = 14,209 MiB
reserve = OS 600 + lightraild 128 + one sandbox 768, plus a small margin
```

A 12.86 GiB model (13,169 MiB) therefore has only about 1,040 MiB for KV and compute buffers. Those models are **conditional**: they stay in the matrix only if onboarding proves they fit at `12,288` context with a 768 MiB test process running at the same time.

The GGUFs below are staged and SHA-256 verified on `lenovo-llm`. The `gpt-oss:20b` row uses Ollama's blob, which may not load in upstream `llama-server`; if it does not, stage an upstream-compatible GGUF.

| Staged GGUF File | Architecture (Total / Active) | Disk Size | Target `q8_0` Context | CPU Speed (gen / prefill tok/s) | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpt-oss:20b`** *(Ollama blob)* | MoE (`20.9B` / **`3.6B`**) | `~13 GB` (`MXFP4`) | `12,288` | **Measured `5.28 / 16.83`** (Ollama, 8,192 ctx, no speculation) | Reasoning baseline. Needs the think-cap: one benchmark task spent all 3,072 output tokens thinking and returned no code. Uses sliding-window attention. |
| **`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`** | MoE (`15.7B` / **`2.4B`**) | `9.65 GiB` | `16,384 – 24,576` | Pending (estimate `8–15`) | Fewest active parameters and the most RAM headroom. |
| **`Ling-Coder-lite.i1-Q4_K_M.gguf`** | MoE (`16.8B` / **`2.75B`**) | `10.41 GiB` | `16,384 – 24,576` | Pending (estimate `8–14`) | Code-specialized MoE with comfortable headroom. |
| **`gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`** | MoE (`26B` / **`4.0B`**) | `12.66 GiB` | `12,288` *(conditional)* | Pending (estimate `5–9`) | Larger general MoE at 4-bit. |
| **`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`** | MoE (`30.5B` / **`3.3B`**) | `12.86 GiB` | `12,288` *(conditional)* | Pending (estimate `6–11`) | Non-thinking agentic coder. |
| **`GLM-4.7-Flash-UD-Q3_K_XL.gguf`** | MoE (`30B` / **`3.0B`**) | `12.84 GiB` | `12,288` *(conditional)* | Pending (estimate `6–11`) | Tool-use MoE. |
| **`Devstral-Small-2-24B-Instruct-2512-IQ4_XS.gguf`** | Dense (`24B`) | `11.90 GiB` | `12,288` | Pending (estimate `2–4`) | Dense control: tests whether accuracy makes up for speed on overnight work. |
| **`qwen2.5-coder-0.5b-instruct-q8_0.gguf`** | Dense draft (`0.5B`) | `0.63 GiB` | *(draft only)* | Pending | Draft model for targets with a compatible vocabulary and at least 1 GiB spare. Not viable with the conditional models. |

`qwen3.5:9b` (Ollama) measured `4.19 / 14.9` tok/s. Estimates are unverified and are replaced as results arrive. No budget may be derived from an estimate.

### 4.3 Automated Hardware & Model Onboarding (`lr model onboard` / `lr model tune`)
1. **RAM Fit Probe**: Loads the model at the candidate `ctx`, fills the context, then runs a 768 MiB memory-touching process in the sandbox. Passes only if there is no swap activity, no sustained major-fault growth in `llama-server`, and no OOM event. Steps `ctx` down until it passes or falls below `12,288`, at which point the model is rejected.
2. **Throughput Matrix Search (`autotune.go`)**: Runs a fixed 512-token code prefill + 256-token Go/Python edit generation across:
   * Generation threads `-t ∈ {4, 5, 6, 8}`.
   * Batch prefill threads `-tb ∈ {4, 6, 8}`.
   * Speculative mode `∈ {none, ngram-cache, ngram-simple, ngram-mod, draft-simple if it fits}`.
   * **Heat-soak first**: at least 5 minutes of load before timing. In the host stress test the CPU fell from about 3.6 GHz to 2.1–2.4 GHz within 15–30 s, so cold numbers overstate 24/7 speed.
3. **Capability & Profile Registration**: Records the model's reasoning start/end sequences, checks grammar adherence and prompt-cache reuse, runs the `evals/` suite, and stores a `ModelProfile` row. Switching models is `lr model activate <id>`, applied between runs.
4. **Budget Derivation**: Computes default run budgets from the measured rates:

```text
turn_s = new_prompt_tokens / prompt_tps + (think_tokens + action_tokens) / gen_tps
run_s  = cold_prefill + max_turns * turn_s + compactions * compaction_prefill + verify time
```

   At the measured gpt-oss rates, a typical turn (600 new prompt tokens, 400 output tokens) takes about 112 s, so 40 turns need about 75 minutes before verification. The default budget is therefore **40 turns and 7,200 s of active wall time**. Submitting a run whose turns cannot fit its wall budget returns a warning with the estimate.

### 4.4 Think-Cap (`thinkcap.go`)
Each phase sets `MaxThinkTokens` (`ORIENT: 0`, `PLAN: 1000`, `ACT: 250`, `DIAGNOSE: 900`, `REVIEW: 250`) and a separate `MaxActionTokens` (`512`, except ACT: `2,048`).

`llama-server` enforces the thinking cap inside one request. LightRail does not abort and resend the stream. Each `/completion` request sends:

| Field | Value |
| :--- | :--- |
| `reasoning_budget_tokens` | The phase's `MaxThinkTokens` |
| `reasoning_budget_start_tag` | From the model profile |
| `reasoning_budget_end_tags` | From the model profile; the **first** entry is what gets forced |
| `reasoning_budget_message` | `\n[Budget reached: commit to a concrete action now.]` |
| `grammar`, `grammar_lazy: true`, `grammar_triggers` | Phase grammar, triggered by the end of thinking, so thinking itself is unconstrained |
| `n_predict` | `MaxThinkTokens + MaxActionTokens` plus the forced sequence |

Initial profile values, to be confirmed for each model in the Layer 0 spike:

| Family | Start | End (first is forced) |
| :--- | :--- | :--- |
| `<think>` models | `<think>` | `</think>` |
| gpt-oss (harmony) | `<\|channel\|>analysis<\|message\|>` | `<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>`, then `<\|end\|>` |
| Non-thinking | *(none)* | *(none; grammar applies from the first token, `grammar_lazy: false`)* |

Rules:
* The rendered prompt must stop **before** the start tag. The budget counter only arms when it sees the start tag generated.
* For `MaxThinkTokens = 0`, render an already-closed thinking block in the prompt and apply the grammar from the first token.
* **A grammar guarantees valid syntax only for output that finishes.** If generation stops on `n_predict` inside an action, LightRail discards the action, changes nothing on disk, and appends an observation asking for a smaller edit. Two truncations in a row on the same target return the run to PLAN.

---

## 5. Artificial Context Expansion: Memory Data Structures (`internal/memory`)

### 5.1 The Append-Only Prompt Arena (`arena.go`)
KV reuse ends at the first byte that differs from the previous prompt. At a measured `~17 tok/s` prefill, re-reading 8,000 tokens costs about 8 minutes. So between compactions, **every prompt is the previous prompt plus new bytes at the end.** Nothing already sent is edited.

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ ZONE 0: IMMUTABLE KERNEL (~900 tok)                                        │
│ • Coding rules, JSON action envelope, schemas for every phase's tools      │
│ • Byte-identical across every run for a given model and LightRail version  │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 1: FROZEN TASK FRAME (<= 1,800 tok)                                   │
│ • Task spec, acceptance_criteria, verify_cmds, file_refs, policies         │
│ • Scoped project notes (from ptm_note or the caller)                       │
│ • PageRank-weighted AST repo outline biased toward file_refs               │
│ • Signatures of the top matching Bank tools and cards                      │
│ • Built once in ORIENT, then byte-identical for the whole run              │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 2: APPEND-ONLY LOG (the rest of the context)                          │
│ • Thinking, actions, observations, phase changes, failure cards            │
│ • Register updates, newly triggered Bank cards, steering messages          │
│ • One-line status on each observation: phase, turns left, verifies left    │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 3: GENERATION HEADROOM (2,560 tok reserved)                           │
│ • Phase-capped thinking + grammar-constrained action                       │
└────────────────────────────────────────────────────────────────────────────┘
```

**Registers.** `plan`, `interfaces`, `invariants`, and `graveyard` live in SQLite. An update is appended to the log as a short entry; the latest entry wins. The model writes them through the optional `note` field on any action (§8.1), so recording a fact costs no extra turn. `graveyard` is maintained automatically.

**Compaction.** The log is rewritten only when it would otherwise reach Zone 3, and preferably at a phase boundary once it is 70% full:
1. Restore the KV file saved at the end of Zone 1 (`<run_id>_zone1.bin`). This avoids a cache rewind, which sliding-window models such as gpt-oss may only be able to do by re-reading the whole prompt.
2. Append one fresh block: the current registers, one-line tombstones for older turns, any steering messages still in force, and the last `K=3` turns in full without their thinking.
3. Target 35% of the log's capacity, so compactions are rare. Full original turns stay in `run_turns`.

A matching `<model_id>_zone0.bin` gives every new run a prefilled kernel.

**Acceptance test.** On every turn that is not a compaction, `tokens_evaluated` may exceed the newly appended tokens by at most 32. Telemetry records `cache_miss_tokens` per turn, and a breach raises a warning event.

### 5.2 Call-Stack Focus Frames (`push_focus` / `pop_focus` in `frames.go`)
Gives a small-context model room for side investigations without filling the main log:
* **`push_focus(goal, max_turns=5)`**: saves the parent state to `run_frames` and slot 0 to `kv_slots/<run_id>_frame_<d>.bin`, restores the Zone 1 KV file, and appends the child goal. Maximum depth is `3`. Frames are read-only.
* **`pop_focus(summary, pin_to_interfaces?)`**: restores the parent's KV file and appends `[Focus Result: <goal>] -> <summary>` (`<= 150 tokens`), plus any pinned signatures.
* A frame that uses up `max_turns` is popped automatically with its latest notes as the summary.
* KV files are deleted when the run ends.

### 5.3 Episodic Attempt Ledger & AST Cycle Breaker (`ledger.go`)
* On every `VERIFY` transition, LightRail computes `ast_state_hash = BLAKE3(sorted(rel_path + normalized_ast_tokens))` across all modified files and inserts a row into `episodic_attempts(run_id, attempt_no, hypothesis, ast_state_hash, touched_files, touched_symbols, exit_code, error_fingerprint, diagnostic_card)`.
* **Hard Anti-Loop Rule**:
  * If `ast_state_hash` equals *any* previously failed `ast_state_hash` in the same run, LightRail flags an **Oscillation Fault**, automatically updates the `graveyard` register, forces transition back to `PLAN`, and forbids repeating edits to the exact same symbol without either running an `inspect` tool or changing the `plan` register.
  * After `MaxFailedHypotheses` (default `3` distinct failed hypotheses, or `MaxVerifyAttempts = 6`), LightRail halts cleanly and emits an `ESCALATE` receipt with the structured `graveyard` + minimal failing output.

---

## 6. Three-Tier Language-Agnostic Code Intelligence (`internal/codeintel`)

LightRail is never locked to a fixed language list. Every code read, search, edit, and verification request resolves through the highest available tier for each file extension:

### 6.1 Tier 0 — Universal Text & Structural Layer (Every File Type)
* **`code_search(query, kind: text, path_glob?)`**: Wraps `ripgrep --json`, returning ranked matches capped at `150 lines` with exact file/line pointers.
* **`code_read(path, lines: [start, end])`**: Capped at `160 lines` per call to prevent context flooding; auto-annotates indentation/brace depth boundaries.
* **`edit(op: replace_text, path, old_block, new_block)`**: Requires `old_block` to match **uniquely** once in `path` (with whitespace-normalized fallback diagnostics if indentation drifted).

### 6.2 Tier 1 — Universal `tree-sitter` AST Graph (40+ Languages In-Process)
Uses `go-tree-sitter` compiled grammars (shipping Go, Python, Rust, TypeScript/JS, C/C++, Bash, SQL, TOML/YAML/JSON, HTML/CSS, Java, Zig, Ruby out of the box):
* **Content-Addressed Symbol Cache**: Keyed in SQLite by `BLAKE3(file_bytes)` -> `ast_blobs` & `ast_symbols(blob_hash, symbol_path, kind, signature, doc_head, start_line, end_line, start_byte, end_byte, refs_json)`. Re-indexing unchanged files across runs costs **`0 ms`**.
* **AST Tools Exposed to the Model**:
  * `code_read(path, outline)` -> Compact tree of package/imports/types/functions/methods with signatures and line spans (`~85–92%` fewer tokens than reading the whole file).
  * `code_read(path, symbol: <symbol_path>)` -> Exact source + leading doc comment of `Server.handleRun` or `TTLLRUCache.put`.
  * `code_search(query, kind: refs)` -> Combines `tree-sitter` identifier spans across workspace files to distinguish definitions, calls, and imports (no heavy LSP daemon needed).
  * `edit(op: replace_symbol, path, symbol_path, new_source)` & `edit(op: insert_after, path, anchor_symbol, new_source)` -> Byte-exact AST node replacement!
* **`<5 ms` Pre-Write Syntax Gate**: Before *any* edit (`edit` or `bank_apply`) is kept, `tree-sitter` parses the candidate buffer in memory. If `root.HasError()` introduces new `ERROR`/`MISSING` AST nodes, the edit is **rejected immediately** with the exact 5-line caret snippet and zero wasted test runs.

### 6.3 Tier 2 — Declarative Toolchain Adapters (`configs/toolchains.toml`)
Zero idle RAM; invokes fast native CLI tools inside the sandbox after syntax check passes and exposes stdlib/dependency documentation lookup:

```toml
[languages.go]
extensions = [".go"]
detect_roots = ["go.mod"]
prepare      = ["go", "mod", "download"]          # network on, before the model starts
lock_files   = ["go.mod", "go.sum"]
test_results = "go-test-json"                      # enables per-test baseline comparison
format_check = ["gofmt", "-e", "{file}"]
auto_format  = ["gofmt", "-w", "{file}"]
fast_lint    = ["go", "vet", "{pkg_dir}"]
targeted_test = ["go", "test", "-count=1", "-timeout=30s", "-run", "{test_regex}", "{pkg_dir}"]
doc_lookup   = ["go", "doc", "{query}"]

[languages.python]
extensions = [".py", ".pyi"]
detect_roots = ["pyproject.toml", "setup.py", "requirements.txt"]
prepare      = ["lightrail-pyenv", "--wheels-only", "{root}"]   # LightRail helper: builds a venv per lock hash
lock_files   = ["pyproject.toml", "requirements.txt", "uv.lock", "poetry.lock"]
test_results = "pytest-junit"
format_check = ["python3", "-m", "py_compile", "{file}"]
fast_lint    = ["ruff", "check", "--output-format=concise", "{file}"]
targeted_test = ["pytest", "-q", "-x", "--tb=short", "-k", "{test_filter}", "{test_target}"]
doc_lookup   = ["python3", "-m", "pydoc", "{query}"]

# Drop in [languages.rust], [languages.typescript], [languages.c], etc. with zero Go recompilation.
```

* **`lookup(source: doc, query, lang)` Tool**: Lets the model look up exact `go doc net/http.Server` or `pydoc collections.OrderedDict` / installed dependency signatures in `40 ms` instead of hallucinating API methods.

---

## 7. The Living Capability Bank (`internal/bank`)

The Living Capability Bank serves **both** as **cognitive prosthetics during reasoning/investigation (`inspect`)** and as **high-accuracy token compression during code modification (`transform`, `snippet`, `card`)**.

### 7.1 The Four Unified Bank Modes

| Mode | Allowed Phases | Mutates Files? | Execution Mechanism | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`inspect`** | `PLAN`, `DIAGNOSE` | **No** *(read-only bwrap)* | Executable program/script (Go binary, Python, POSIX sh, or `ast-grep` scan) taking JSON stdin -> structured Markdown/JSON stdout (`<= 300 tok`). | Offloads multi-file tracing, interface matrix checks, schema comparisons, micro-fuzzing, and empirical hypothesis probes from neural `<think>` tokens into exact code execution. |
| **`transform`** | `ACT` | **Yes** *(checkpointed)* | Parameterized `ast-grep` YAML rewrite rule OR executable codemod (Go `go/ast`, Python `LibCST`/AST, sh) taking JSON args. | Performs structural or multi-site refactoring in milliseconds from a 20-token tool call with 0% typo rate. |
| **`snippet`** | `ACT` | **Yes** *(or returns buffer)* | Verified, lint-clean Go `text/template` code blueprint with typed parameters + target symbol insertion anchor. | Expands 50–250 lines of idiomatic, pre-tested architecture (worker pools, caches, HTTP test harnesses) from a 20-token call. |
| **`card`** | *Passive (All)* | **No** | `<= 120`-token Markdown rule/idiom added to the prompt when active files/imports/errors match `triggers`. | Eliminates recurring model pitfalls and enforces repo idioms without requiring the model to search. |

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

[args_schema]                       # Validated before invocation; converted to JSON Schema for MCP clients
interface_name = { type = "string", required = true, description = "Target Go interface identifier" }
pkg_glob       = { type = "string", default = "./..." }

[triggers]                          # Used for auto-surfacing & FTS5 boosting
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
   * SQLite FTS5 (`bm25(bank_fts, 0.0, 5.0, 2.0, 3.0)`; the first weight belongs to the unindexed `id` column) indexes `(title, summary, keywords_and_imports)` filtered by active workspace languages.
   * Final rank: $\text{BM25} \times (0.5 + \text{WilsonLowerBound}(\text{invocations} - \text{exec\_errors}, \text{invocations}))$, sorted ascending because FTS5 returns more negative scores for better matches.
   * The top 5 callable entries have their 1-line signatures frozen into Zone 1 at ORIENT. Cards triggered later are appended to the log once each. `lookup(source: bank, query)` finds more on demand.
2. **Manual / Cloud Curation Workflow (Your Primary Seeding Path)**:
   * Using `lr bank push ./dir` or MCP tool `bank_upsert` from T3 Code / Claude / Gemini on your Mac or Pi, you push new `inspect` analyzers, `transform` codemods, `snippet` blueprints, or `card` rules directly over the LAN.
   * `lightraild` immediately runs `[verification].test_cmd` in the sandbox. A passing entry enters `staging/`. It reaches `verified/` through an explicit promote: `lr bank push --promote`, `bank_promote`, or the dashboard. The author writes the self-test, so passing it does not show that the entry is useful or safe for every future run.
3. **Local Post-Run Harvester (`harvester.go`)**:
   * During `PLAN`/`DIAGNOSE`, the model has a `/scratch` directory inside its sandbox where it may run short one-off Python/Go/shell diagnostic probes (`run_probe`).
   * When a run succeeds (`verify_passed = 1`), `harvester.go` records any scratch probe that preceded the winning hypothesis into `bank/staging/` (visible via `GET /v1/bank/staging` and MCP `bank_list_staging`) so you—or a manual cloud session reviewing `staging/`—can polish and promote the best ones into permanent `inspect` tools with one command!
4. **Telemetry & Fault Quarantine (`scoring.go`)**:
   * Tracks `invocations`, `exec_errors`, `runs_used`, `runs_passed`, `lines_survived`, and `tokens_saved_est`.
   * An entry is quarantined automatically only for **faults of its own**: its self-test fails, or at least 30% of 10 or more invocations end in an execution error, a timeout, or output rejected by the syntax gate.
   * Run pass rate is reported but never triggers quarantine. A small model fails many runs for unrelated reasons, so a pass-rate cutoff would remove good tools that happen to be used on hard tasks.
5. **Measuring Whether the Bank Helps**:
   * `lr eval compare --bank on,off` runs the same eval tasks with the Bank enabled and hidden, using the same model and seeds. It reports the difference in solved tasks, active time, and tokens.
   * Compare the **whole Bank**, not each entry. Ten tasks, two arms, and three seeds is 60 runs, or several days on this host. Per-entry comparisons would take months.
   * Run it once when the seed Bank is complete and again after major changes, at `background` priority.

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

## 8. The Bounded Execution State Machine (`internal/engine`)

Each phase exposes **at most 6 tools**, enforced by that phase's grammar. All schemas sit in Zone 0, so changing phase never changes the prompt prefix.

```text
  [TaskPacket]
       │
       ▼
 ┌───────────┐  No LLM. Stage workspace, prepare dependencies (§9.2), index AST,
 │ 1. ORIENT │  run baseline verify_cmds, build Zones 0-1
 └─────┬─────┘
       ▼
 ┌───────────┐  Think 1000 | read-only sandbox | 6 tools
 │ 2. PLAN   │◄─────────────────────────────────────────────┐
 └─────┬─────┘  ends with commit_plan                       │
       ▼                                                    │
 ┌───────────┐  Think 250 | checkpoint taken | 6 tools      │
 │ 3. ACT    │◄───────────────────────────┐                 │
 └─────┬─────┘  ends with ready_to_verify │                 │
       ▼                                  │                 │
 ┌───────────┐  No LLM. Format/lint ->    │                 │
 │ 4. VERIFY │  targeted test ->          │                 │
 └─────┬─────┘  verify_cmds               │                 │
       ▼                                  │                 │
 ┌───────────┐  failed, first miss on ────┘                 │
 │ 5. DECIDE │  this plan                                   │
 │           │  2 misses on one hypothesis, or oscillation ─┘ (PLAN in DIAGNOSE mode)
 └─────┬─────┘  3 failed hypotheses, or a budget cap ──► ESCALATE (keep best partial diff)
       ▼ passed
 ┌───────────┐  Think 250 | one turn. Map each acceptance criterion to evidence
 │ 6. REVIEW │  an unmet criterion returns to PLAN once, if budget remains
 └─────┬─────┘
       ▼
     DONE receipt
```

### 8.1 Phase Tool Sets

| Tool | Replaces | PLAN / DIAGNOSE | Focus frame | ACT |
| :--- | :--- | :---: | :---: | :---: |
| `code_read(path, outline \| symbol \| lines)` | `code_outline`, `code_read_symbol`, `read_span` | ✓ | ✓ | ✓ |
| `code_search(query, kind: text \| refs, path_glob?)` | `search_text`, `code_find_refs` | ✓ | ✓ | ✓ |
| `lookup(source: doc \| bank, query, lang?)` | `code_doc`, `bank_search` | ✓ | ✓ | |
| `run_probe(inspect_id + args \| scratch code)` | `run_inspect_tool`, `run_scratch_probe` | ✓ | ✓ | |
| `push_focus(goal, max_turns?)` | | ✓ | ✓ *(depth < 3)* | |
| `pop_focus(summary, pin_to_interfaces?)` | | | ✓ | |
| `commit_plan(hypothesis, target_files, planned_edits)` | | ✓ | | |
| `edit(op, path, ...)` | `edit_replace`, `code_replace_symbol`, `code_insert_after`, `create_file`, `delete_file` | | | ✓ |
| `bank_apply(id, args)` | `run_transform_tool`, `expand_snippet` | | | ✓ |
| `rollback_attempt()` | | | | ✓ |
| `ready_to_verify()` | | | | ✓ |
| **Total** | | **6** | **6** | **6** |

* `edit.op` is one of `replace_text`, `replace_symbol`, `insert_after`, `create`, `delete`. The grammar gives each `op` its own argument shape.
* ACT includes reading and searching because the model must see current text to match `old_block`, and must be able to re-read its own edits.
* The action envelope is `{"tool": ..., "args": {...}, "note"?: {"slot": "plan|interfaces|invariants", "text": ...}}`. `note` replaces `mem_write`.
* REVIEW has no tools. Its grammar accepts only the criteria report.

### 8.2 What "Done" Means
Exit code 0 is necessary but not sufficient.

1. **Baseline.** ORIENT records each verify command's exit code and, where the toolchain adapter can parse them, individual test results.
2. **Verify rule.** Every `verify_cmd` must exit 0. With `allow_baseline_failures: true`, remaining failures must be a subset of the baseline failures by test ID. If results cannot be parsed per test, this option is rejected at submission.
3. **Non-empty diff.** An empty diff never yields `done`. It yields `escalated` with reason `no_change_needed`, plus the model's explanation.
4. **Test protection (`test_edit_policy`: `add_only | allow | forbid`, default `add_only`).** Under `add_only` the model may add tests but not change or delete existing test functions, fixtures, or test configuration. This is enforced by AST comparison with the baseline.
5. **Evidence strength.** The receipt's `verification` field is one of:
   * `fail_to_pass`: a test that failed on the baseline code now passes. Newly added tests are also run against the baseline code to check this.
   * `regression_only`: everything passes, but nothing proves the new behavior.
   * `no_regression`: passed under `allow_baseline_failures`.
   * `none`: no `verify_cmds` were supplied; only syntax and lint were checked.
6. **Criteria report.** REVIEW lists every acceptance criterion as `met`, `unmet`, or `unverified`, with file and line or test name. This is the model's own claim and is labelled that way.

The Pi decides what it will merge. A sensible default is to auto-merge only `fail_to_pass` with no `unmet` or `unverified` criteria.

### 8.3 Queueing and Steering
There is one model slot, so exactly one run is active. Every other request takes one of two paths:

* **Queue.** New runs and chat requests wait in a persistent queue ordered by `priority` (`interactive` > `normal` > `background`), then by arrival. The active run is not preempted. Streaming chat clients receive keep-alives while queued. Non-streaming chat requests receive `429` with `Retry-After` when the expected wait exceeds `chat_max_wait` (default `60s`), because most clients would time out anyway.
* **Steer.** `POST /v1/runs/{id}/messages` adds guidance to the active run. It is appended to the log at the next turn boundary as a user instruction, so it costs only its own tokens and keeps the KV cache.

```json
{ "text": "Reuse the existing metrics package instead of adding counters.",
  "replan": false, "interrupt": false,
  "amend": { "file_refs_add": ["internal/metrics/**"] } }
```

* `replan: true` returns the run to PLAN. This does not count as a failed hypothesis.
* `interrupt: true` stops the current generation immediately and discards the incomplete action.
* Free text cannot widen file scope or change `verify_cmds`; those need an explicit `amend`.
* Steering received after a successful VERIFY forces another VERIFY before DONE.
* Every steering message is stored, survives compaction and restarts, and appears in the receipt.

### 8.4 Crash Recovery
Runs last for hours on a machine that runs 24/7, so a restart must not lose them. The unit of recovery is the **turn**.

**Commit order for each turn:**
1. Insert a `run_turns` row with the parsed action and state `started`.
2. Execute the action.
3. Write and `fsync` any new file contents to the CAS, then store the workspace manifest.
4. In one transaction: mark the turn `committed`, store its observation and manifest hash, and update registers, phase, and counters.

**On startup**, before accepting work, `lightraild` kills leftover sandbox cgroups and then, for the run in state `running`:
1. Restores the workspace to the last committed manifest (§2.3).
2. Re-executes a `started` but uncommitted action from that clean state. This is safe because sandboxed actions have no network and no effects outside the workspace. An incomplete generation is simply generated again.
3. Rebuilds the prompt from `run_turns` and checks its hash against the last committed prompt hash. It restores the newest KV file whose recorded model, build, and prefix hash match; otherwise it prefills from scratch.
4. Increments `recovery_count` and emits a `recovered` event. After 3 recoveries without a newly committed turn, the run becomes `failed` with reason `crash_loop` and the queue continues.

**Other cases:**
* **`llama-server` dies alone**: the supervisor restarts it with backoff and retries the turn. Three crashes in 10 minutes pause the queue and raise a visible alert.
* **Restart during VERIFY**: VERIFY runs again from the start.
* **Callbacks** (`ptm_finish`): written to an `outbox` table in the same transaction that finishes the run, then delivered with retries and an idempotency key.
* **Budgets** count active time only. Downtime and queue time are excluded.
* **Database**: `synchronous=FULL`, because WAL with `NORMAL` can lose the latest commits on power loss. The write rate is low enough that the cost is negligible.

**Acceptance test.** `kill -9` the daemon, `llama-server`, and a sandboxed test at random points during an eval run. Each run must finish with a workspace that matches its manifest and no duplicated turn.

### 8.5 Zero-Turn Output Compression (`internal/verify/compress.go`)
Raw compiler and test outputs regularly exceed 3,000 tokens of noise. `compress.go` deterministically distills `VERIFY` output to **`<= 200 tokens`**:
* Strips passing `[ PASS ]` lines, progress bars, download logs, and duplicate Go/Python traceback frames inside stdlib/site-packages.
* Extracts: `(1) failing command & exit code`, `(2) up to 3 primary compiler/assertion failure locations`, `(3) local variable diff if pytest/go-cmp`, and `(4) auto-extracted 7-line source window around the first error line`.
* Reports sandbox limits plainly, for example `killed: exceeded 768 MiB` or `timed out after 300 s`, so the model does not treat them as logic errors.

---

## 9. Sandbox & Hardware Watchdogs (`internal/sandbox`, `internal/llama`)

### 9.1 What the Sandbox Is For
This is a private, single-user machine, so the sandbox is not a defence against hostile users. It exists because code written by a small model runs unattended around the clock, and it contains three kinds of accident:
1. **Memory**: a runaway test must not push a 13 GiB model out of RAM.
2. **Damage**: a bad script must not alter the host, the Bank, the database, or another run's files.
3. **Reproducibility**: no network and a known file tree, so a passing result means the same thing tomorrow.

Keep it small: one `bubblewrap` wrapper with three profiles. No seccomp policy, containers, or images.

| Profile | Used by | Workspace | Network | Memory | Timeout |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ro` | `run_probe`, linters, doc lookup | read-only, writable `/scratch` | off | 768 MiB | 60 s |
| `rw` | `bank_apply`, formatters, VERIFY | read-write | off | 768 MiB | 300 s |
| `prepare` | dependency download in ORIENT | read-only | **on** | 768 MiB | 600 s |

`lightraild` runs as the unprivileged `lightrail` user, never as `admin`, which has passwordless sudo on this host.

### 9.2 Dependencies
Runs are offline, so dependencies are fetched before the model starts:
* ORIENT runs the adapter's `prepare` commands (for example `go mod download`, or building a virtualenv from wheels only) in the `prepare` profile. Results are cached by the hash of the lock files.
* The Go module cache and virtualenvs are read-only during the run. `GOCACHE` is writable and persists per repository so that builds stay warm.
* If an in-scope edit changes a dependency file, LightRail repeats `prepare` once before VERIFY. A failed `prepare` escalates with reason `dependencies_unavailable`.

### 9.3 Process Isolation and OOM Behavior
The systemd unit delegates its cgroup (§12.2), and `lightraild` manages three children:

```text
lightraild.service/            Delegate=yes, OOMPolicy=continue
├── daemon/                    lightraild itself (DelegateSubgroup=daemon)
├── llama/                     memory.low = weights + KV, memory.swap.max = 0
└── sandbox/<command_id>/      memory.max = 768M, memory.swap.max = 0,
                               memory.oom.group = 1, pids.max = 128
```

* `memory.oom.group` kills the whole test process tree together. `OOMPolicy=continue` stops systemd from shutting down the service when that happens.
* Sandboxed processes start with `oom_score_adj = 800`, so the kernel picks them before the model if the whole host runs short.
* Sandboxed processes start with an **empty environment** plus an explicit allowlist (`PATH`, `HOME`, `GOCACHE`, `GOMODCACHE`, `GOFLAGS`, `LANG`). In particular, the daemon's `GOMEMLIMIT` must not leak into Go builds.
* One sandboxed command runs at a time, and never while the model is generating.
* Cancel and timeout use `cgroup.kill`.

### 9.4 Hardware Watchdog (`supervisor.go`)
Polls every 2 seconds and between turns:
* **Memory**: `MemAvailable` alone is misleading, because memory-mapped model weights can count as reclaimable. The watchdog also tracks `/proc/pressure/memory` (add `psi=1` to the kernel command line if the file is missing), `llama-server` major faults, and swap activity.
  * Warning (`MemAvailable < 600 MiB`, or `some avg10 > 10`): no new sandbox command starts.
  * Critical (`MemAvailable < 300 MiB`, or `full avg10 > 10`): the active sandbox command is killed and reported as a memory-limit failure.
  * Starting thresholds; tune them in Layer 0.
* **Temperature**: if the CPU package stays above `86°C` for `> 30s`, pause between turns until it falls below `76°C`.

---

## 10. SQLite Exocortex Schema (`internal/store/migrations/001_init.sql`)

Single embedded SQLite database at `/var/lib/lightrail/state.db` (`PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON; PRAGMA cache_size=-8192; PRAGMA mmap_size=0;`). Memory mapping is off because a 64 MiB map could use up half the daemon's memory target by itself.

```sql
CREATE TABLE model_profiles (
    id                TEXT PRIMARY KEY,
    gguf_path         TEXT NOT NULL,
    llama_commit      TEXT NOT NULL, -- build the profile was tuned on
    total_params_b    REAL,
    active_params_b   REAL,
    ctx_size          INTEGER NOT NULL,
    kv_type           TEXT NOT NULL DEFAULT 'q8_0',
    threads_gen       INTEGER NOT NULL,
    threads_batch     INTEGER NOT NULL,
    speculative_mode  TEXT NOT NULL, -- a --spec-type value
    draft_gguf_path   TEXT,
    think_start_tag   TEXT,          -- NULL for non-thinking models
    think_end_tags_json TEXT,        -- ordered; the first is forced
    peak_rss_mib      INTEGER,
    eval_pass_rate    REAL,
    avg_gen_tps       REAL,          -- heat-soaked
    avg_prompt_tps    REAL,          -- heat-soaked
    is_active         INTEGER NOT NULL DEFAULT 0,
    tuned_at          TEXT NOT NULL
);

CREATE TABLE ast_blobs (
    blake3            TEXT PRIMARY KEY,
    lang              TEXT NOT NULL,
    byte_size         INTEGER NOT NULL,
    outline_compact   TEXT NOT NULL,
    imports_json      TEXT NOT NULL,
    indexed_at        TEXT NOT NULL
);

CREATE TABLE ast_symbols (
    blob_hash         TEXT NOT NULL REFERENCES ast_blobs(blake3) ON DELETE CASCADE,
    symbol_path       TEXT NOT NULL,
    kind              TEXT NOT NULL,
    signature         TEXT NOT NULL,
    doc_head          TEXT,
    start_line        INTEGER NOT NULL,
    end_line          INTEGER NOT NULL,
    start_byte        INTEGER NOT NULL,
    end_byte          INTEGER NOT NULL,
    refs_json         TEXT NOT NULL,
    PRIMARY KEY (blob_hash, start_byte, symbol_path)
);
CREATE INDEX ast_symbols_path ON ast_symbols(symbol_path);

CREATE TABLE runs (
    id                TEXT PRIMARY KEY,
    external_task_key TEXT,          -- e.g. 'PTM-142'
    kind              TEXT NOT NULL DEFAULT 'task', -- 'task' | 'chat' | 'eval'
    priority          INTEGER NOT NULL DEFAULT 1,   -- 0 interactive, 1 normal, 2 background
    status            TEXT NOT NULL, -- 'queued'|'running'|'done'|'escalated'|'failed'|'canceled'
    phase             TEXT NOT NULL,
    spec_json         TEXT NOT NULL, -- Full TaskPacket, including amendments
    model_id          TEXT,          -- set when the run starts
    turns_used        INTEGER NOT NULL DEFAULT 0,
    verify_attempts   INTEGER NOT NULL DEFAULT 0,
    verify_passed     INTEGER NOT NULL DEFAULT 0,
    verification      TEXT,          -- 'fail_to_pass'|'regression_only'|'no_regression'|'none'
    baseline_json     TEXT,          -- baseline exit codes and per-test results
    criteria_json     TEXT,          -- REVIEW report
    recovery_count    INTEGER NOT NULL DEFAULT 0, -- reset when a new turn commits
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    cached_tokens     INTEGER NOT NULL DEFAULT 0,
    cache_miss_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    think_tokens      INTEGER NOT NULL DEFAULT 0,
    tokens_saved_est  INTEGER NOT NULL DEFAULT 0,
    active_ms         INTEGER NOT NULL DEFAULT 0, -- excludes queue time and downtime
    escalation_reason TEXT,
    resolution_report TEXT,
    unified_diff      TEXT,
    changed_files_json TEXT,
    created_at        TEXT NOT NULL,
    started_at        TEXT,
    finished_at       TEXT
);
CREATE INDEX runs_queue ON runs(status, priority, created_at);

CREATE TABLE run_turns (              -- turn journal and full-output archive
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    turn_no           INTEGER NOT NULL,
    frame_depth       INTEGER NOT NULL DEFAULT 0,
    phase             TEXT NOT NULL,
    state             TEXT NOT NULL, -- 'started' | 'committed'
    think_text        TEXT,
    action_json       TEXT NOT NULL,
    observation       TEXT,
    prompt_hash       TEXT,          -- hash of the prompt after this turn
    manifest_hash     TEXT,          -- workspace state after this turn
    prompt_tokens     INTEGER,
    evaluated_tokens  INTEGER,
    output_tokens     INTEGER,
    started_at        TEXT NOT NULL,
    committed_at      TEXT,
    PRIMARY KEY (run_id, turn_no)
);

CREATE TABLE run_registers (
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    slot              TEXT NOT NULL, -- 'plan'|'interfaces'|'invariants'|'graveyard'
    turn_no           INTEGER NOT NULL,
    content           TEXT NOT NULL,
    PRIMARY KEY (run_id, slot, turn_no)
);

CREATE TABLE run_frames (
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    depth             INTEGER NOT NULL,
    goal              TEXT NOT NULL,
    max_turns         INTEGER NOT NULL,
    parent_turn_no    INTEGER NOT NULL,
    parent_prompt_hash TEXT NOT NULL,
    PRIMARY KEY (run_id, depth)
);

CREATE TABLE run_compactions (        -- lets recovery rebuild the prompt exactly
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    after_turn_no     INTEGER NOT NULL,
    block_text        TEXT NOT NULL,
    PRIMARY KEY (run_id, after_turn_no)
);

CREATE TABLE run_messages (           -- steering
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    text              TEXT NOT NULL,
    replan            INTEGER NOT NULL DEFAULT 0,
    amend_json        TEXT,
    applied_turn_no   INTEGER,       -- NULL until it enters the log
    created_at        TEXT NOT NULL
);

CREATE TABLE run_events (             -- backs SSE resume and the dashboard timeline
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT REFERENCES runs(id) ON DELETE CASCADE,
    type              TEXT NOT NULL,
    data_json         TEXT NOT NULL,
    created_at        TEXT NOT NULL
);
CREATE INDEX run_events_run ON run_events(run_id, id);

CREATE TABLE manifests (
    hash              TEXT PRIMARY KEY,
    files_json        TEXT NOT NULL  -- [{path, blake3, size, mode}]
);

CREATE TABLE kv_files (
    path              TEXT PRIMARY KEY,
    run_id            TEXT REFERENCES runs(id) ON DELETE CASCADE, -- NULL for a model's Zone 0 file
    model_id          TEXT NOT NULL,
    llama_commit      TEXT NOT NULL,
    ctx_size          INTEGER NOT NULL,
    prefix_hash       TEXT NOT NULL,
    n_tokens          INTEGER NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE outbox (
    idempotency_key   TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    target            TEXT NOT NULL,
    payload_json      TEXT NOT NULL,
    attempts          INTEGER NOT NULL DEFAULT 0,
    next_attempt_at   TEXT NOT NULL,
    delivered_at      TEXT
);

CREATE TABLE episodic_attempts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    attempt_no        INTEGER NOT NULL,
    hypothesis        TEXT NOT NULL,
    ast_state_hash    TEXT NOT NULL,
    touched_files     TEXT NOT NULL,
    touched_symbols   TEXT NOT NULL,
    exit_code         INTEGER NOT NULL,
    error_fingerprint TEXT,
    diagnostic_card   TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    UNIQUE (run_id, attempt_no)
);

CREATE TABLE bank_entries (
    id                TEXT PRIMARY KEY CHECK (id GLOB '[a-z]*' AND id NOT GLOB '*[^a-z0-9_]*'),
    version           INTEGER NOT NULL DEFAULT 1,
    state             TEXT NOT NULL, -- 'verified' | 'staging' | 'quarantine'
    quarantine_reason TEXT,
    mode              TEXT NOT NULL, -- 'inspect' | 'transform' | 'snippet' | 'card'
    languages_csv     TEXT NOT NULL,
    title             TEXT NOT NULL,
    summary           TEXT NOT NULL,
    manifest_toml     TEXT NOT NULL,
    dir_path          TEXT NOT NULL,
    invocations       INTEGER NOT NULL DEFAULT 0,
    exec_errors       INTEGER NOT NULL DEFAULT 0,
    runs_used         INTEGER NOT NULL DEFAULT 0, -- reporting only
    runs_passed       INTEGER NOT NULL DEFAULT 0, -- reporting only
    lines_survived    INTEGER NOT NULL DEFAULT 0,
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
-- bank_fts is updated in the same transaction as bank_entries.
-- bm25() takes one weight per column, INCLUDING the unindexed id:
--   ORDER BY bm25(bank_fts, 0.0, 5.0, 2.0, 3.0)   -- more negative is better
```

---

## 11. Network Surfaces (`internal/server`)

`lightraild` serves four surfaces from one HTTP listener on port `8420`: the REST API, MCP, the OpenAI-compatible proxy, and a live dashboard.

**Access model: no login for now.** This is a single-user appliance on a private tailnet, so there are no tokens or accounts. Three cheap rules make that reasonable:
1. **Bind only to `127.0.0.1` and the `tailscale0` address**, never to `0.0.0.0` or the Wi-Fi address. Tailscale already authenticates devices and encrypts traffic. Startup fails if the configured address is a wildcard.
2. **Block cross-site browser requests.** Without a login, any web page open on a tailnet device could otherwise send requests to the API. Reject unknown `Host` headers and foreign `Origin` headers, and require `Content-Type: application/json` on writes that carry JSON.
3. **`git_ref` URLs and `ptm` callback URLs must match `allowed_source_hosts`** in the config.

Add tokens before exposing the port outside the tailnet or letting another person onto it. The config keeps `auth.mode = "none"` as an explicit setting so a token mode can be added later.

### 11.1 Surface 1 — Task Execution, CAS & Bank REST API (`/v1/*`)

#### `POST /v1/runs` — Submit Autonomous Coding Task
```json
{
  "external_task_key": "PTM-142",
  "priority": "normal",
  "workspace": {
    "type": "git_ref",
    "repo_url": "http://pi.lan:PORT/my-service.git",
    "commit_sha": "7c9f2a1b4e8d..."
  },
  "spec": {
    "title": "Add context cancellation and TTL eviction metrics to Cache",
    "description": "Detailed task requirements in Markdown...",
    "acceptance_criteria": "Cache.Get/Put record hits/misses/evictions; all unit & race tests pass.",
    "file_refs": ["internal/cache/cache.go", "internal/cache/cache_test.go"],
    "file_scope_policy": "strict",
    "test_edit_policy": "add_only",
    "allow_baseline_failures": false,
    "verify_cmds": ["go test -race ./internal/cache/..."],
    "scoped_notes": [
      "Use atomic.Uint64 counters, not mutex-locked map counters, on the hot path."
    ]
  },
  "budget": {
    "max_turns": 40,
    "max_verify_attempts": 6,
    "max_wall_seconds": 7200
  }
}
```
* **Response (`202 Accepted`)**: `{ "run_id": "lr_01J...", "status": "queued", "events_url": "/v1/runs/lr_01J.../events" }`
* **Companion Endpoints**:
  * `GET /v1/runs/{id}` -> Full `RunReceipt` including `status` (`done` | `escalated` | `failed`), `resolution_report`, `changed_files`, `unified_diff`, and `ptm`-compatible `telemetry` (`input_tokens`, `cached_tokens`, `output_tokens`, `duration_ms`, `verify_attempts`, `verify_passed`, `escalated`, `escalation_reason`). Also includes `verification`, `criteria`, `baseline`, `steering`, and `recovery_count` (§8.2–8.4). The `ptm` field `duration_ms` is filled from `active_ms`.
  * `GET /v1/runs/{id}/events` -> Server-Sent Events (SSE) live stream, resumable with `Last-Event-ID`: `phase_change`, `prefill_progress`, `token`, `think_cap_triggered`, `tool_call`, `tool_result`, `bank_hit`, `verify_result`, `compaction`, `steered`, `recovered`, `warning`, `done`. `GET /v1/events` streams all runs plus system status.
  * `GET /v1/runs/{id}/artifacts` -> Downloads `tar.zst` of modified/created files + `patch.diff`.
  * `POST /v1/runs/{id}/messages` -> Steers the active run, or amends a queued one (§8.3).
  * `POST /v1/runs/{id}/cancel` -> Cleanly aborts active turn/sandbox.
  * `GET /v1/runs?status=&limit=`, `GET /v1/queue`, `PATCH /v1/queue/{id}` (priority), `POST /v1/queue/pause`, `POST /v1/queue/resume` -> Run history and queue control. Pausing lets the active run finish.
  * `POST /v1/runs/ptm-worker` -> Accepts `{ "mcp_url": "http://pi.lan/mcp?worker=PTM-142", "worker_token": "...", "workspace": {...} }`: LightRail connects directly to `ptm` Worker Mode, calls `ptm_task`, executes the full harness loop locally, calls `ptm_finish` (`done` or `escalate` with `evidence`), and returns the artifact bundle to the Pi dispatcher.
  * `POST /v1/cas/missing` & `PUT /v1/cas/blobs/{blake3}` -> Content-addressed workspace upload.
  * `GET/POST /v1/bank/entries`, `GET /v1/bank/staging`, `POST /v1/bank/entries/{id}/promote`, `GET /v1/bank/stats` -> Full Bank management & telemetry over REST.
  * `GET /v1/health` -> Live RAM (`MemAvailable`), CPU temp, active model ID, KV slot cache stats, queue depth.

### 11.2 Surface 2 — Streamable HTTP MCP Server (`POST /mcp`)
Allows T3 Code, Claude Code, `ptm`, or manual sessions on your Mac/Pi to interact with LightRail as an MCP server exposing two tool groups:
1. **Execution & Code Intelligence Tools**:
   * `lightrail_run_submit`, `lightrail_run_status`, `lightrail_run_result`, `lightrail_run_steer`, `lightrail_run_cancel`
   * `lightrail_health`
2. **Living Capability Bank Curation Tools (For Manual + Cloud-Model Library Filling)**:
   * `bank_search { query, mode?, language?, state? }`
   * `bank_get { id }` (reads full manifest, code, self-test, and win-rate telemetry)
   * `bank_upsert { id, manifest_toml, files: { "run.py": "...", "self_test.py": "..." } }` -> Runs the sandboxed `self_test` immediately, reports pass/fail, and stores a passing entry in `staging/`.
   * `bank_list_staging {}` -> Lists diagnostic probes & patterns harvested from overnight runs waiting for curation/promotion.
   * `bank_promote { id }` / `bank_quarantine { id, reason }`

### 11.3 Surface 3 — Augmented OpenAI-Compatible Proxy (`POST /v1/chat/completions`)
Exposes virtual model IDs to any standard OpenAI-compatible client without exposing `llama-server` directly. Chat requests share the single model slot, so they wait in the queue at `interactive` priority (§8.3):
* `model: "lightrail-coder"` -> Single-pass augmented completion: applies tuned Think-Cap (`600 tok`), auto-injects matching passive `card` pitfalls detected from code blocks/imports in the user prompt.
* `model: "lightrail-coder-verified"` -> Text-in / text-out ephemeral workspace mode (`WorkspaceSource.type = "inline"`): materializes prompt code blocks (or newly generated files) onto NVMe scratch disk, runs `tree-sitter` + Tier-2 linters/self-tests + Capability Bank tools across multi-turn verification, and packages the verified code + concise summary back into a standard assistant text message.
* `model: "lightrail-fast"` -> Think-Cap `0 tok` (non-thinking instant direct code output) for quick autocomplete, commit messages, or transformations.
* `model: "lightrail-plan"` -> Think-Cap `1,500 tok` optimized for architectural decomposition and root-cause analysis.

### 11.4 Surface 4 — Live Dashboard (`GET /`) and `lr watch`
A page at `http://lenovo-llm:8420/` shows what LightRail is doing right now. It is static HTML, CSS, and plain JavaScript embedded in the binary with `go:embed`: no Node build and no separate service. It works on a phone and reads the same REST and SSE endpoints as every other client.

| View | Shows | Actions |
| :--- | :--- | :--- |
| **Now** | Task title, phase, current hypothesis, turn and verify counts against budget, elapsed time, live thinking and action text, the running command and its output tail | Steer, interrupt, cancel |
| **Timeline** | One row per turn: tool, target, result, duration, tokens, cache misses. Markers for verifies, compactions, recoveries, and steering. Rows expand to full text | |
| **Changes** | Current diff against the baseline, latest failure card, attempt history | Download patch |
| **Queue** | Waiting runs with priority and estimated start | Add, reprioritize, remove |
| **System** | Model, warm `tok/s`, RAM and memory pressure, CPU temperature and clock, disk, last 24 hours of throughput | Pause or resume the queue |
| **History** | Finished runs with outcome, `verification` strength, duration, and criteria report | Re-run |
| **Bank** | Staged and quarantined entries with their code and self-test results | Promote, quarantine |

* Live tokens are sent as `token` events, batched every 250 ms and not stored. All other events are stored in `run_events`, so a reconnecting client resumes from `Last-Event-ID` with nothing missing.
* Model output and repository text are always rendered as text, never as HTML.
* During prefill, which can take minutes, the page shows progress from `llama-server`'s `return_progress`, so a working run does not look stuck.
* The dashboard must add less than 1% CPU with one viewer connected, because it shares four cores with the model.
* `lr watch [run_id]` gives the Now and Timeline views in a terminal. `lr steer <run_id> "..."` and `lr queue` cover the main actions.

---

## 12. Deployment Layout & Systemd Supervision on `lenovo-llm`

### 12.1 Filesystem Hierarchy
```text
/usr/local/bin/lightraild               # Go daemon binary
/usr/local/bin/lr                       # Local/remote CLI
/usr/local/bin/llama-server             # AVX2-compiled llama.cpp server binary
/usr/local/bin/ast-grep                 # ast-grep binary (do not install as `sg`)
/etc/lightrail/lightrail.toml           # Host configuration
/etc/lightrail/toolchains.toml          # Language adapters
/var/lib/lightrail/
├── state.db                            # SQLite WAL exocortex database
├── models/                             # GGUF model weights & optional 0.5B draft GGUF
├── kv_slots/                           # NVMe KV-cache slot snapshots
├── bank/{verified,staging,quarantine}/ # Living Capability Bank packages
├── mirrors/                            # Read-only bare git transport caches (from Pi)
├── cas/                                # BLAKE3 content-addressed file blobs
└── runs/<run_id>/{work,scratch}/       # Ephemeral NVMe run workspaces (auto-pruned by TTL)
/var/cache/lightrail/                   # gomodcache, per-repo gocache, per-lockfile virtualenvs
```

### 12.2 Systemd Unit (`/etc/systemd/system/lightraild.service`)
```ini
[Unit]
Description=LightRail Coding Harness & Exocortex Appliance
After=network-online.target tailscaled.service
Wants=network-online.target tailscaled.service
# Two loaded 13 GB models would exhaust RAM.
Conflicts=ollama.service

[Service]
Type=notify
NotifyAccess=main
User=lightrail
Group=lightrail
Environment="GOMEMLIMIT=64MiB"
ExecStart=/usr/local/bin/lightraild --config /etc/lightrail/lightrail.toml
Restart=always
RestartSec=3s
WatchdogSec=30s
TimeoutStopSec=60s
StateDirectory=lightrail
CacheDirectory=lightrail

# Let lightraild manage its own child cgroups (§9.3).
Delegate=cpu memory pids
DelegateSubgroup=daemon
OOMPolicy=continue
KillMode=control-group
MemorySwapMax=0
MemoryLow=13500M

# Protects the daemon and model. Sandboxed processes raise their own score to 800.
OOMScoreAdjust=-200
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

* There is deliberately no unit-wide `MemoryMax` or `MemoryHigh`. The model's file-backed weights count toward the unit, so a cap near total RAM would throttle the model itself. Limits belong on the sandbox cgroups.
* On `SIGTERM`, `lightraild` finishes or abandons the current action, saves the KV slot if time allows, and exits. Recovery works even if none of that happens.
* If the Tailscale address is not up at boot, the daemon serves on loopback and retries the tailnet bind every 5 seconds.
* The watchdog ping comes from the scheduler loop, not a separate timer, so a hung engine is actually restarted. Long prefills must not block that loop.

### 12.3 Host Provisioning
As of 2026-12-16 the host has `git`, `python3`, and Ollama, but not the tools below. It also has Debian's own `/usr/bin/sg`, a login utility, so the ast-grep binary is installed and called as `ast-grep`, never `sg`.

| Need | Source |
| :--- | :--- |
| `bubblewrap`, `ripgrep`, `python3-venv`, `python3-pytest`, `gcc`, `libc6-dev` | Debian packages. `gcc` is required by `go test -race`. |
| `go` (1.23+) | Debian package or pinned upstream tarball |
| `ruff`, `ast-grep` | Pinned release binaries with recorded checksums |
| `llama-server` | Built on the host from the pinned commit with AVX2 |

* Create the `lightrail` system user and give it ownership of `/var/lib/lightrail` (currently owned by `admin`).
* `lightraild` needs CGO for tree-sitter. Build it on `lenovo-llm`, or with an x86-64 cross-compiler if building on the ARM Pi.
* Languages beyond the built-in grammars require a rebuild. New Tier-2 toolchains do not.

### 12.4 Running 24/7
* **Queue**: overnight work is submitted as `background`, so daytime `interactive` work goes first once the active run finishes.
* **Idle time**: when the queue is empty, LightRail may run evals at `background` priority if `idle_evals = true` (default `false`).
* **Retention**: workspaces 3 days; turns, events, and diffs 30 days; run summaries indefinitely; KV files until their run ends; CAS blobs until nothing references them. If free disk falls below 20 GiB, prune the oldest first and stop accepting runs if that is not enough.
* **Updates**: `unattended-upgrades` is installed on the host. A reboot mid-run is handled by crash recovery.

---

## 13. Ordered Implementation Layers

Each layer is tested before the next builds on it.

0. **Layer 0 — Feasibility Spike (throwaway code, before anything else)**:
   * Build the pinned `llama-server`. Using one thinking model and one non-thinking model, script a 10-turn append-only conversation and answer:
     1. Does each turn evaluate only its new tokens, including on gpt-oss with its sliding-window attention?
     2. Does restoring the Zone 1 KV file work, and how long does it take?
     3. Does the native reasoning budget hand over cleanly to the lazy grammar with each model's tags?
     4. What is peak memory with a full context and a 768 MiB test process running?
     5. What are the heat-soaked `tok/s`, with and without each n-gram mode?
   * **Exit gate**: if 1 or 2 fails for a model, drop that model or revise §5 before building Layer 1.
1. **Layer 1 — Store, Config & Hardware Supervisor (`internal/store`, `internal/llama`, `internal/tuner`)**:
   * Migrations, `llama-server` supervisor, `/completion` + `/slots` client, think-cap fields, GBNF builder, watchdog, and `lr model onboard` / `lr model tune` across the staged GGUFs.
2. **Layer 2 — Sandbox & Workspace Engine (`internal/sandbox`, `internal/workspace`)**:
   * Delegated cgroups, three `bubblewrap` profiles, dependency preparation, `git_ref` fetcher, CAS, manifests and checkpoints, scope and test-edit policies, diff and artifact bundler.
   * Tests must include: a process that exceeds its memory limit while the model keeps running, and a codemod that edits an undeclared file and is fully rolled back.
3. **Layer 3 — Code Intelligence & Verification (`internal/codeintel`, `internal/verify`)**:
   * Tier-0 search/read/replace, Tier-1 tree-sitter symbol graph and syntax gate, Tier-2 toolchain runner, per-test result parsing, and failure card compressor.
4. **Layer 4 — Engine, Recovery & Basic Visibility (`internal/memory`, `internal/engine`, REST + SSE, `cmd/lr`)**:
   * Append-only arena, compaction, registers, focus frames, state machine, queue, steering, crash recovery, `/v1/runs`, `lr watch`, and the dashboard's Now and Timeline views. The `kill -9` test in §8.4 must pass.
   * This is the first usable version. Run real tasks on it before continuing.
5. **Layer 5 — Capability Bank (`internal/bank`, `seed_bank/`)**:
   * Store, search, runner, harvester, and the 16 seed entries. Measure the Bank on versus off (§7.3).
6. **Layer 6 — Remaining Surfaces**:
   * MCP server, `ptm` worker, chat proxy, the remaining dashboard views, and the full Go and Python `evals/` suite.
