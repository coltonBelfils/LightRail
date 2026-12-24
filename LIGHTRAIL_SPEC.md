# LightRail — Technical Architecture & Complete Specification (v7)

**Target Host:** `lenovo-llm` (Headless Debian 13, Intel Core i7-8550U 4C/8T AVX2, 16 GB DDR4-2400 / `15,745 MiB` (`~15.4 GiB`) usable RAM, 512 GB NVMe SSD, Wi-Fi-only `QCA6174` / no Ethernet NIC)  
**Implementation Language:** Go (1.24+, single daemon binary `lightraild` + CLI `lr`, `GOMEMLIMIT=64MiB`)  
**Inference Backend:** Managed local `llama-server` (`llama.cpp` C++/AVX2 child process on `127.0.0.1`)  
**Callers:** Any client on the tailnet that can send an HTTP or MCP request. LightRail does not know what its callers are or what they do with a result (§1.1).  
**Cloud Boundary:** Strictly air-gapped from paid cloud LLM APIs (`lightraild` never calls external cloud models; external humans/cloud sessions populate and curate LightRail's Living Capability Bank over Tailscale REST/MCP).

---

## 1. Design Philosophy & Hardware Physics

LightRail is an **on-box coding exocortex and execution harness** purpose-built to turn a memory- and bandwidth-constrained local CPU server (`lenovo-llm`) into a reliable 24/7 software engineering appliance on the tailnet.

### 1.1 Physical Constraints Driving Every Design Choice
1. **Strict `15,745 MiB` (`~15.4 GiB`) Usable RAM Envelope**:
   * A capable `15B–30B` sparse Mixture-of-Experts (MoE) coding model in 3–4-bit GGUF (or a `24B` dense control) consumes **~9.7–13.8 GiB** of RAM.
   * Linux kernel + buffers need ~0.6 GiB; sandboxed test runners (`go test`, `pytest`) need up to `512–768 MiB` transient headroom.
   * Therefore, `lightraild` itself **must stay under `128 MiB` total RSS** (`GOMEMLIMIT=64MiB` for the Go heap; the rest covers SQLite and CGO `tree-sitter` memory, which that limit does not control). Every CGO `tree-sitter` `Parser`, `Tree`, `Query`, and `TreeCursor` must be explicitly `.Close()`d, SQLite connection pools must be strictly bounded (because `cache_size` applies per connection), and `lightraild` calls glibc `malloc_trim(0)` after large repo indexing passes. It never spawns persistent 500 MB Language Server (`gopls`/`pyright`) daemons, and quantizes KV caches (`q8_0`) to fit **16,384–24,576 context tokens**, depending on the model (§4.2).
2. **CPU Memory-Bandwidth Physics (measured on `gpt-oss:20b`: `~17 tok/s` prefill, `~5.3 tok/s` generation)**:
   * An uncached 8,000-token prefill costs about 8 minutes. **Prompts are append-only token-ID sequences between compactions (§5.1).**
   * Verbose uncontrolled `<think>` traces starve output token budgets. **Reasoning tokens must be phase-budgeted.**
   * Every 400-line boilerplate block or multi-file trace offloaded from neural token generation into a **deterministic Capability Bank script, `ast-grep` codemod, or blueprint** saves minutes of generation time and removes a source of errors.
3. **LightRail Is a Standalone Appliance**: a job goes in, a result comes out.
   * **The caller owns everything around the job**: canonical repositories, branches, commits, merges, credentials, task tracking, scheduling across projects, retries with a different model, and what to do with the result. LightRail keeps only its own execution queue (§8.3).
   * **LightRail owns one job at a time**: fetching the source, single-task isolated NVMe workspace staging, multi-turn code intelligence, artificial context paging, the Living Capability Bank (`inspect` reasoning tools + `transform` codemods + `snippet` templates + `card` pitfalls), sandboxed test verification, and returning a **verified Unified Diff Patch + Modified File Bundle + Telemetry Receipt**.
   * **No caller-specific code.** LightRail's code, configuration, database, and API must not name, detect, or special-case any task tracker, orchestrator, or other caller. A system with its own task format translates it to and from the job API (§11.1) on its own side.
   * **LightRail never contacts its callers.** They submit, then poll or stream the result. The only outbound connections are fetching source from `allowed_source_hosts` and downloading dependencies in the `prepare` profiles (§9.2).
   * **The LLM inside LightRail never sees or invokes `git`.**

---

## 2. Workspace Architecture: Local NVMe Execution Without LLM Git Access

### 2.1 Why Files Materialize on `lenovo-llm`'s Local NVMe SSD
Running an LLM against raw text snippets in prompts (without files on disk) prevents repo-wide `tree-sitter` indexing, `ripgrep`, `ast-grep` codemods, diagnostic `inspect` scripts, and local `go test` / `pytest` verification. Conversely, editing files remotely over Wi-Fi (NFS/SSHFS) introduces 20x–50x filesystem `stat()/open()` latency during Go/Python builds and puts compilation load on the file server.

LightRail therefore materializes an **ephemeral, isolated working directory on `lenovo-llm`'s local NVMe SSD** for each run, and leaves all Git workflow to the caller.

### 2.2 Pluggable `WorkspaceSource` Transport Modes
Callers supply one of four workspace sources when starting a run:

1. **`git_ref` *(Primary: fetch one commit over Git)***:
   * Payload: `{ "type": "git_ref", "repo_url": "http://git-host:PORT/repos/foo.git", "commit_sha": "<40-hex>", "subpath": "" }`
   * **`subpath`** (optional) names the directory to work in, for repositories holding several projects. The whole commit is still staged, so shared code outside it resolves. It sets the working directory for `verify_cmds` and toolchain commands and centres the repo outline. **All paths stay relative to the repository root** (`file_refs`, tool arguments, manifests, the receipt, and the patch), so the patch always applies from the root with `git apply`. A missing, non-directory, or escaping `subpath` is rejected at staging with `invalid_subpath`.
   * **Git server prerequisite**: `repo_url` must point to a Git **Smart HTTP** endpoint (`git-http-backend` or equivalent) that forwards the `Git-Protocol` header, so the fetch uses protocol v2, which allows fetching a commit by SHA. If the endpoint falls back to protocol v0, it also needs `uploadpack.allowReachableSHA1InWant=true`; otherwise the fetch fails with `Server does not allow request for unadvertised object`.
   * `lightraild` acquires a per-repo lock on `/var/lib/lightrail/mirrors/<repo-hash>.git`. If the commit is already there, no network is used. Otherwise it runs `git -c protocol.version=2 -c http.followRedirects=false fetch --no-tags <repo_url> <commit_sha>:refs/lightrail/<commit_sha>`, disabling HTTP 30x redirects so `allowed_source_hosts` cannot be bypassed, and retrying transient Wi-Fi drops with exponential backoff.
   * **The destination ref is required.** Git tells the server what it already has by listing its refs. Without one, every new commit downloads the whole history again, and the fetched objects are open to garbage collection. `refs/lightrail/*` refs unused for `mirrors_idle_days` are deleted, but the newest one in each mirror is kept while the mirror exists.
   * The target tree is written into `/var/lib/lightrail/runs/<run_id>/work/` **without mounting or exposing `.git` inside the sandbox**. Files are written from the raw blobs, not with `git archive`, whose `export-ignore` and `export-subst` attributes would change the tree.
   * Repositories containing `.gitmodules` or gitlink entries are rejected at staging with `submodules_unsupported` so builds never fail ambiguously offline.
   * Repositories containing Git LFS pointer files (blobs starting with `version https://git-lfs.github.com/spec/v1`) are rejected at staging with `lfs_unsupported`, listing the paths. Otherwise the model and the tests would read pointers instead of the real content. Callers that need these files can upload the full tree through `cas_manifest` / `archive`.
   * No GitHub credentials, SSH keys, branch names, or push permissions exist on `lenovo-llm`.
2. **`cas_manifest` / `archive` *(Zero-Git Tailnet Upload for Any Client)***:
   * Content-Addressed Storage (`/var/lib/lightrail/cas/<blake3_prefix>/<blake3>`).
   * **`cas_manifest`**: the client POSTs `[{path, blake3, size, mode}]` to `POST /v1/cas/missing`, and `lightraild` returns only the unknown hashes. The client uploads those with `PUT /v1/cas/blobs/{blake3}`, then submits `{ "type": "cas_manifest", "files": [{path, blake3, size, mode}] }`.
   * `mode` is an octal string of permission bits, such as `"0644"` or `"0755"`.
   * **`archive`** (small workspaces): the client sends one `tar.zst` to `POST /v1/cas/archive` (`Content-Type: application/zstd`) and gets back `{ "manifest_hash": "..." }`, then submits `{ "type": "archive", "manifest_hash": "..." }`. Unpacking rejects absolute paths, `..` segments, links, and device files with `invalid_archive`, and stops at `archive_max_mib` of unpacked data.
   * `lightraild` **copies** the tree into `/var/lib/lightrail/runs/<run_id>/work/`. It never hardlinks: an in-place write through a hardlink would corrupt the stored blob.
3. **`local_path` *(On-Box Self-Tests & Evals)***:
   * Payload: `{ "type": "local_path", "path": "/abs/dir" }`
   * Copies a local directory on `lenovo-llm` into `/var/lib/lightrail/runs/<run_id>/work/`.
   * Restricted to loopback (`127.0.0.1`) callers or paths explicitly inside `allowed_local_roots` (empty by default for remote tailnet callers) so a tailnet request cannot stage host files like `/etc` or `/var/lib/lightrail/state.db`.
4. **`inline` *(Text-In / Text-Out Ephemeral Scratchpad Mode)***:
   * Payload: `{ "type": "inline", "files": { "snippet.go": "..." } }` **or** `{ "type": "inline", "prompt": "..." }` with raw prompt text containing fenced code blocks (or a pure generation prompt with no input files).
   * Pre-engine ingestion automatically extracts fenced code blocks (inferring filenames/extensions such as `input.go`, `input.py`, or caller-named virtual files) and writes them to `/var/lib/lightrail/runs/<run_id>/work/`. If `.go` files lack a `go.mod`, LightRail initializes an ephemeral `module scratch` `go.mod` and, when third-party imports are present, runs `go mod tidy` in the `prepare_inline` sandbox profile (§9.1), the only network-enabled profile that writes `/work` directly. This happens before the baseline manifest is captured; stdlib-only snippets require no network, so `go vet` / `go test` work out of the box.
   * The engine runs the **exact same** `tree-sitter`, Living Capability Bank, and sandboxed test/lint verification loop on those ephemeral files, then packages the resulting files + explanation directly back into a single text/JSON reply (`response_text` + `inline_files` map on `RunReceipt`, and optionally via `model: "lightrail-coder-verified"` on `/v1/chat/completions`).

### 2.3 Checkpoints, Containment, Scope Policy & Artifact Extraction
* **Host-Side Symlink Containment**: Because `lightraild` reads, edits, hashes, and archives `/var/lib/lightrail/runs/<run_id>/work/` outside `bubblewrap`, every host-side workspace path operation (`code_read`, `code_search`, `edit`, rescan, BLAKE3 hashing, `tar.zst` bundling) must enforce strict root containment (Go 1.24 `os.Root`). Symlinks pointing outside `/work` (or symlink path segments) are rejected at staging and on reads; if created by `bank_apply` or a formatter, rescan rejects them and rolls back the step.
* **Manifests**: A manifest lists every workspace file (`rel_path -> blake3, size, mode`). Build outputs and tool caches (`__pycache__`, `.pytest_cache`, adapter-declared paths) are excluded. **The baseline manifest is captured as soon as staging finishes, before any `prepare` or `verify_cmds` command runs**, stored in `runs.baseline_manifest_hash`, and every file it names is copied into the CAS. For `git_ref` runs it is therefore exactly the tree of `commit_sha`, so the final patch applies to that commit.
* **Checkpoints by Comparison, Not by Hook**: After every step that can write (`edit`, `bank_apply`, formatters, VERIFY), LightRail rescans the workspace, copies any new file contents into the CAS, and stores a new manifest. This catches files a codemod or test changed without declaring them. The rescan re-hashes only files whose size, mtime, ctime, or inode changed.
  * `Rollback(manifest)` restores any earlier checkpoint exactly, including deletions and newly created files.
  * The host filesystem is ext4, which has no reflinks, so all copies are real copies. CAS blobs are read-only and written by `write temp -> fsync file -> rename -> fsync parent directory`; without the last step a power cut can lose a file that was already renamed. Directory syncs are batched, once per affected directory per turn. Bank packages are written the same way.
* **VERIFY Must Not Change Source**: Formatters run before VERIFY and their edits are kept. Files changed by the tests themselves are restored afterwards and reported in the receipt. The same rule covers the baseline run in ORIENT: LightRail restores the baseline manifest after it, so files a test rewrites never enter the baseline or the patch.
* **File Scope Enforcement (`file_scope_policy`: `off | warn | strict`, default `warn`)**:
  * `off`: no check.
  * `warn`: edits outside the declared `file_refs` are allowed. Each such file raises a `warning` event and is listed in the receipt as `out_of_scope_files`.
  * `strict` with an empty `file_refs` is rejected at submission with `invalid_scope`.
  * When `strict`, edits outside declared `file_refs` (glob/directory/file patterns) are rejected before touching disk. Files changed outside scope by a `bank_apply` or formatter are detected by the rescan, and the whole step is rolled back. One exception: if a dependency file such as `go.mod` is in scope, the lock files that LightRail itself regenerates from it (§9.2) are in scope too.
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
│   ├── lightrail.example.toml          # Daemon, RAM guard, sandbox, retention, and llama-server config
│   └── toolchains.toml                 # Declarative Tier-2 language adapters (Go, Python, Rust, TS, C...)
├── deploy/
│   ├── lightrail.slice                 # Top-level systemd slice owning MemoryLow protection
│   ├── lightraild.service              # Delegated systemd unit (Watchdog, OOMPolicy=continue)
│   ├── check-units.sh                  # Root host check of both units, run from /run (nothing installed)
│   └── check-memory-low.sh             # Root host check that the slice's memory.low reaches llama/ (§9.3)
├── scripts/
│   └── lightrail-pyenv                 # Lock-hashed offline wheel-only venv builder (backed by uv)
├── internal/
│   ├── api/                            # Canonical types: TaskPacket, RunReceipt, BankEntry, Event
│   ├── server/
│   │   ├── http.go                     # Mux mounting /v1/*, /mcp, /v1/chat/completions
│   │   ├── runs_handler.go             # POST /v1/runs, SSE stream, patch/artifact download, cancel
│   │   ├── mcp_server.go               # Streamable HTTP MCP server (run + Bank + CodeIntel tools)
│   │   ├── openai_proxy.go             # Augmented /v1/chat/completions (lightrail-coder, -plan, -fast)
│   │   ├── guard.go                    # Bind check, Host/Origin/Sec-Fetch-Site check, allowed_source_hosts
│   │   └── dashboard/                  # Embedded static live dashboard (go:embed)
│   ├── llama/
│   │   ├── supervisor.go               # Process lifecycle, /health, MemAvailable & thermal guards
│   │   ├── client.go                   # Direct llama-server token-ID /completion, /tokenize, /slots
│   │   ├── grammar.go                  # Phase-specific GBNF / JSON-Schema builders
│   │   └── thinkcap.go                 # Per-phase native reasoning-budget & unarmed-tag guard
│   ├── tuner/
│   │   ├── onboard.go                  # RAM fit probe: max safe ctx and cache settings
│   │   ├── format.go                   # Chat formats (ChatML, Harmony, GLM) and their detection
│   │   ├── capability.go               # Think profile, leak scan, grammar, cache reuse and restore checks
│   │   └── autotune.go                 # Heat-soaked matrix bench (-t/-tb, --spec-type under grammar)
│   ├── workspace/
│   │   ├── manager.go                  # git_ref mirror, CAS blob store, root-contained workspace staging
│   │   ├── snapshot.go                 # Manifest checkpoint/rollback & pure-Go unified diff
│   │   └── scope.go                    # file_scope_policy & test_edit_policy enforcement
│   ├── sandbox/
│   │   ├── cgroup.go                   # Delegated cgroup v2 tree, limits & CLONE_INTO_CGROUP spawn
│   │   └── bwrap.go                    # bubblewrap profiles
│   ├── codeintel/
│   │   ├── tier0_text.go               # ripgrep JSON wrapper, block slicer, anchor search_replace
│   │   ├── tier1_treesitter.go         # go-tree-sitter AST symbol graph & <5ms syntax gate
│   │   └── tier2_toolchain.go          # Declarative toolchains.toml runner & structured test parsing
│   ├── memory/
│   │   ├── arena.go                    # Append-only token-ID prompt composer & compaction
│   │   ├── registers.go                # Working-memory slots, appended on change
│   │   ├── frames.go                   # push_focus / pop_focus stack backed by NVMe KV-slot files
│   │   └── ledger.go                   # Episodic attempt log & comment/whitespace-normalized AST breaker
│   ├── bank/
│   │   ├── store.go                    # SQLite FTS5 + immutable hashed packages (4 modes, live staging)
│   │   ├── runner.go                   # Sandboxed execution of inspect & transform tools + ast-grep
│   │   ├── harvester.go                # Post-run scratch script & recurring-pattern staging extractor
│   │   └── scoring.go                  # Smoothed success ranking, telemetry & fault quarantine
│   ├── verify/
│   │   ├── pipeline.go                 # Tier-1 syntax -> Tier-2 fast check -> Task verify_cmds
│   │   └── compress.go                 # Raw compiler/test output -> <=200-token Structured Failure Card
│   ├── engine/
│   │   ├── statemachine.go             # ORIENT -> PLAN -> ACT -> VERIFY -> DECIDE -> REVIEW
│   │   ├── queue.go                    # Priority queue & steering messages
│   │   └── recovery.go                 # Turn journal replay
│   └── store/
│       ├── sqlite.go                   # Bounded WAL SQLite pool (1 writer + <=2 readers, synchronous=FULL)
│       └── migrations/001_init.sql     # Full relational + FTS5 schema
├── seed_bank/                          # Built-in verified Go, Python & universal bank entries (Tier A + B)
└── evals/                              # Deterministic Go + Python benchmark tasks (starter set in Layer 4)
```

---

## 4. Inference Layer, Auto-Tuner & 16 GB Sparse MoE Strategy (`internal/llama`, `internal/tuner`)

### 4.1 Direct `llama-server` Control
`lightraild` spawns and supervises `llama-server` on `127.0.0.1:8081`, replacing Ollama for LightRail workloads. **The `llama.cpp` build is pinned by commit** because its flags change often. Flags and request fields in this section were checked against master at `e14727229fb6b5abacc03f2e4d77e02a3f30b861` (2026-12-16). Moving the pin requires re-running the Layer 0 spike (§13).

```text
llama-server --host 127.0.0.1 --port 8081 -m <gguf> -c <ctx> -t <gen> -tb <batch>
  --parallel 1
  --load-mode none                   # weights in private memory, not reclaimable page cache (§9.4)
  --cache-type-k <k> --cache-type-v <v> --flash-attn <on|off>   # from the model profile (item 1)
  -ub <ubatch>                       # from the model profile; llama-server's default is 512
  --cache-ram 0                      # default is up to 8192 MiB of extra host RAM
  --ctx-checkpoints 2                # default is 32; used (and costs RAM) only on sliding-window and hybrid models
  [--swa-full]                       # only if an SWA model needs it for exact slot restore; gpt-oss does not (§13 item 0.2)
  --slot-save-path /var/lib/lightrail/kv_slots
  --spec-type <none|ngram-simple|ngram-mod|draft-simple>   # chosen by autotune (§4.3)
  [--spec-ngram-mod-n-min <n> --spec-ngram-mod-n-max <n>]   # ngram-mod draft length, chosen with the mode
  [--model-draft <draft_gguf>]       # only when spec-type = draft-simple
```

1. **KV cache types, Flash Attention & SWA Policy**: Each model profile records its K and V cache types, flash attention on or off, `-ub` and `--swa-full` (`kv_type_k`, `kv_type_v`, `flash_attn`, `ubatch`, `swa_full` in `model_profiles`; the cache settings also in `kv_files`, because a saved KV file restores only into the same settings). `q8_0` roughly halves KV RAM compared with `f16`. `llama-server` refuses to start with a quantized V cache and flash attention off, so a profile with `--flash-attn off` uses an `f16` V cache. MLA models such as `GLM-4.7-Flash` cache no separate V and cannot mix K and V types at all (`model does not support different K (q8_0) and V (f16) cache types`), so with flash attention off they need `f16` for both (LTRL-64).
   * **On this CPU, flash attention costs time for every token already in the context.** Measured on 2026-12-19 with the pinned build at about 1,700 tokens of context, turning it off raised generation from `6.50` to `8.16` tok/s for `Qwen3-Coder-30B` `UD-Q3_K_XL` and from `4.54` to `5.19` for `UD-IQ3_XXS`, and the gap widens with depth (§4.2, long-context table). Onboarding therefore measures both settings at depth (§4.3) and keeps the faster one that fits.
   * **The primary runs with flash attention off** (user decision, 2026-12-19): `Qwen3-Coder-30B` `UD-IQ3_XXS` with `--flash-attn off --cache-type-k q8_0 --cache-type-v f16 -ub 128 -t 8 -tb 8`. Without flash attention, llama-server keeps the attention scores of one batch in its compute buffer: `ctx × ub × heads × 4` bytes, `256 MiB` for the primary at `16,384` with `-ub 128` (`512 MiB` at `-ub 256`, which would not fit). It is reserved at load but its pages are committed only as the context fills, so available memory falls during a run and is returned only when `llama-server` exits. Measured on 2026-12-20, llama-server's private memory grew by about 1.1 times this buffer (`252 MiB` by 14,300 tokens); the fit arithmetic (§4.2, §4.3) must count it, and fit probes must fill the context before measuring. `-t 8` was about 10% faster than `-t 4` for generation.
   * Quantized KV and flash attention (plus whether `--swa-full` is required for fast KV slot restore without re-prefill) must still be verified during onboarding on MLA (`DeepSeek-Coder-V2-Lite`, `GLM-4.7-Flash`) and SWA/hybrid (`gpt-oss`, `gemma-4`) architectures. Coding quality at each KV type is checked by `evals/`, not assumed.
2. **Single slot**: all KV memory serves the active run. `POST /slots/0?action=save` and `action=restore` persist prefilled KV state to NVMe, which replaces minutes of CPU prefill. **At the pin, restoring a truncated slot file crashes `llama-server`** (measured 2026-12-20), so LightRail fsyncs each file after saving, records its size in `kv_files.byte_size`, and before any restore checks the size and the file's `ggsq` magic. A file that fails is a miss: it is deleted and the prompt is prefilled from scratch.
3. **Speculative decoding**: n-gram modes draft from text already in context and need no second model. Speculation is **off unless `--spec-type` is set**; passing a lookup-cache file alone does nothing, and the old `--draft-max` / `--draft-min` flags now abort startup. `llama.cpp` may automatically disable or fail edge cases with speculative decoding on grammar-constrained requests, so autotune tests `--spec-type` **with the phase grammar and reasoning budget active** and enables a mode only if it is both stable and faster than `none` on this host.
   * **Measured on 2026-12-19** (Layer 0 Question 5, heat-soaked, three edit actions under an edit grammar): every mode was stable, with the grammar and the budget, and every action parsed. Only one setting beat `none`: `ngram-mod` with short drafts (`--spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16`) on `gpt-oss-20b`, `6.09` against `5.74` tok/s (`+13%` on an edit that copies existing code, `0%` on new code). On `Qwen3-Coder-30B` `UD-IQ3_XXS`, `none` was fastest (`5.32` tok/s); `ngram-mod`'s default `48–64`-token drafts cost `14%` and `ngram-cache` `38%`. Code inside a JSON action is escaped (`\n`, `\t`, `\"`), so it matches the prompt's raw code only within lines, which limits what n-gram drafting can copy. Prompt speed does not depend on the mode.
   * **Confirmed on 2026-12-20** (overnight tuning run: heat-soaked, the production cache settings, three edit actions per mode under the edit grammar, two separate runs of `none` and of the short-draft mode; logs in `~lightrail/spike/logs/tune`). Every action parsed and found its `old_block`.
     * `gpt-oss`: `ngram-mod` 8/16 reached `5.97` and `6.00` tok/s against `5.62` and `5.65` for `none`, `+6%` in both runs (`+12%` on the rename, which copies code; `0%` on the new test). `ngram-mod` with its default drafts lost `6%`, and `ngram-simple` lost `7%`.
     * `Qwen3-Coder`: `none` reached `5.15` and `5.14` tok/s; `ngram-mod` 8/16 lost `3%`.
     * Threads: `-t 6 -tb 8` was slower than `-t 8 -tb 8` for both (`Qwen3-Coder` `−11%`, `gpt-oss` `−7%`).
     * Prompt speed was `17.7` tok/s for `gpt-oss` and `16.0` for `Qwen3-Coder` in every mode.
     * Layer 0 settings: `gpt-oss` uses `ngram-mod` with `--spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16`; `Qwen3-Coder` uses `none`; both use `-t 8 -tb 8`.
   * **Onboarding results (LTRL-97, 2026-12-22 to 2026-12-23):** on the tuner's two-edit workload (§4.3 item 2), `gpt-oss-coder` chose `ngram-mod 8/16` (`−16%` vs `none`), `Qwen3-Coder` chose `ngram-mod 8/16` for its speed profile (`−14%` vs `none`) and `ngram-mod` with default `48/64` drafts for its accuracy profile (`−19%` vs `none`), and `GLM-4.7-Flash` chose `none` (no mode reached the `5%` margin); see §4.2.
4. **Token-ID `/completion` (No String Re-Tokenization)**: LightRail renders prompts as an append-only **`[]int` token-ID array** and posts `prompt: [<int>, ...]` to `/completion` with `stream: true`, `cache_prompt: true`, `return_tokens: true`, `return_progress: true`, `grammar`, `preserved_tokens`, and the reasoning-budget fields (§4.4).
   * Trusted chat/channel delimiters are tokenized via `POST /tokenize` with `parse_special: true`.
   * Untrusted task descriptions, repository code, tool outputs, and failure cards are tokenized with **`SafeTokenizer`**. `parse_special: false` alone does **not** stop special-token injection at the pinned build: `llama.cpp` matches *user-defined* tokens inside plain text whatever `parse_special` says, and at load it re-marks some control tokens as user-defined. Measured in Layer 0 (Question 3a), `Qwen3-Coder` leaks 6 tokens this way (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) and `gpt-oss` 1,074 (`<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|constrain|>` and 1,069 reserved tokens). `SafeTokenizer`:
     1. reads the model's special set from the GGUF: every token whose `tokenizer.ggml.token_type` is neither normal (`1`) nor byte (`6`);
     2. cuts the untrusted text after the first character of every occurrence of any special token's text (one Aho–Corasick pass), so no piece can contain a whole special token;
     3. tokenizes the pieces separately with `parse_special: false` and joins the IDs;
     4. **refuses** the text if any special ID remains (possible only for a one-character special token), rather than ever letting it through.

     The model still sees the same characters, spelled with ordinary tokens; each cut costs 1–4 tokens, and text with no special-token strings tokenizes exactly as before. Onboarding repeats this check for every model (§4.3 item 3).
   * **Streaming token-ID extraction rules (verified at pinned commit `e1472722`)**:
     * In `stream: true` mode, `llama-server`'s final summary chunk returns `"tokens": []`, while prefill progress chunks (`prompt_progress != nil`) serialize a default `completion_token_output{}` emitting **`"tokens": [0]`** (measured in Layer 0; `0` is a real token ID, so a `tok < 0` check catches nothing). `client.go` MUST ignore `tokens` on any chunk where `prompt_progress` is present.
     * `llama-server` pushes `result.tok` into `tokens` *before* checking EOG (`llama_vocab_is_eog`) or string `stop` antiprompts (`STOP_TYPE_WORD`, which truncates `content` text without truncating `tokens`). LightRail therefore terminates actions via GBNF grammar completion + native model EOG tokens (avoiding mid-token string `stop` mismatches), and `client.go` strips any trailing EOG token before handing generated tokens to `arena.go`, so `arena.go` owns turn-closing delimiters cleanly and never double-appends `<|end|>` / `<|im_end|>`.
     * **Dropped-token repair**: when a character spans several tokens (some emoji and CJK), the pinned server holds back the partial character and then streams a chunk carrying only the **last** token's ID. The earlier IDs are never sent. `client.go` MUST compare its running count of received IDs with `tokens_predicted` on every generated chunk. On a gap of `k`:
       1. Tokenize that chunk's `content` with `parse_special: false`. If it yields exactly `k + 1` IDs and the last equals the received ID, insert the first `k`.
       2. Otherwise, when generation ends, keep every ID that arrived in other chunks and re-tokenize only the text of the gap's chunk (together with any gap chunks right after it) in place of that chunk's IDs, use that for the arena, and record a `token_gap` warning. The next turn may re-read up to one turn of output. (Re-tokenizing the *whole* text would turn a delimiter the model *quoted* as ordinary tokens into the real one, by the same matching as above.)
       3. If the gap is still open when generation ends (cut off mid-character), treat the turn as truncated (§4.4).

       In Layer 0 (Question 3a), step 1 repaired every gap exactly: 14 on `Qwen3-Coder` and 48 on `gpt-oss` over 8 emoji- and CJK-heavy turns, each confirmed by the next turn's `prompt_n`.
     * Filtered generated token IDs are appended verbatim to the run's `[]int` token array rather than re-tokenized from text, eliminating BPE boundary merges across turns.

### 4.2 Staged 16 GB Model Matrix on `lenovo-llm` (`/var/lib/lightrail/models/`)
Memory bandwidth (DDR4-2400 dual channel, `~38.4 GB/s` theoretical peak) bounds `tok/s` through active parameters per token. **RAM fit is decided by measurement, not by GGUF size alone:**

```text
weights + KV(ctx) + compute buffers  <=  MemTotal (15,745 MiB) - 1,900 MiB reserve
                                         = 13,845 MiB
reserve = OS 600 + lightraild 128 + one sandbox 768 + watchdog floor 300 + margin 104
```

The watchdog limits in §9.4 use the same numbers. With the largest allowed model loaded, about `1,172 MiB` is available while no sandbox runs and about `404 MiB` while one uses its full `768 MiB`, so a sandbox inside its own limit never trips the `300 MiB` kill threshold. Changing one of these numbers means changing all of them.

**Measured in Layer 0 (Question 4, 2026-12-19).** On the pinned build at a full `16,384` context, with a `768 MiB` helper in `sandbox/` and no `lightraild` running:

| | `Qwen3-Coder-30B` `UD-IQ3_XXS` (primary settings) | `gpt-oss-20b` (flash attention on, `q8_0` KV, no `--swa-full`) | Budget, without the daemon's `128 MiB` |
| :--- | ---: | ---: | ---: |
| `llama-server` peak RSS | `13,793 MiB` | `13,609 MiB` | `<= 13,845` |
| Available, full context, no sandbox | `1,325 MiB` | `1,520 MiB` | `1,300 MiB` |
| Available, helper holding `768 MiB` | `550 MiB` | `741 MiB` | `532 MiB` |
| Lowest, helper + full-context slot save | `517 MiB` | `726 MiB` | `>= 428 MiB` |

Neither model swapped, faulted pages back in, or logged an OOM event. With `lightraild`'s `128 MiB` subtracted, the primary's worst case is about `389 MiB`, only `89 MiB` above the kill threshold. **The reserve holds but has no slack:** an `-ub` above `128`, `--swa-full` on a sliding-window model, a daemon above `128 MiB`, or a second sandbox slot would use it up. Keep the reserve as it is.

**`16,384` is the minimum context for agent runs.** At `12,288` the append-only log holds only `7,028` tokens, less than the `11,096` that a single `PLAN` visit may generate (seven free turns of `1,512` plus one forced turn of `512`), and an ordinary 40-turn run would compact about 8 times (§5.1).

**KV size rules some models out before any test.** K and V are sized separately, at `34/32` bytes per value for `q8_0`, `2` for `f16` and `18/32` for `q4_0`: `KV MiB = (K values × K bytes + V values × V bytes) per token × ctx / 2^20`. The table uses `q8_0` for both. The values per token below come from the metadata of each published GGUF and the cache code of the pinned `llama.cpp`:

| Model (staged file) | Left for KV + compute | KV at `16,384` | Result |
| :--- | ---: | ---: | :--- |
| `DeepSeek-Coder-V2-Lite` `Q4_K_M` | `3,963 MiB` | `2,295 MiB` | Fits. Conditional at `24,576` (`3,443 MiB`): only `518 MiB` left for compute buffers |
| `Ling-Coder-lite` `Q4_K_M` | `3,185 MiB` | `476 MiB` | KV fits, but **the model's trained context is `4,096`** (GGUF `bailingmoe.context_length`), below `min_ctx` |
| `gemma-4-26B` `UD-IQ4_XS` | `881 MiB` | `~330 MiB` | Conditional. **Never with `--swa-full`**, which needs `1,870 MiB`. Loads on the pinned build: `1,666 MiB` available with flash attention on, `1,389 MiB` off (LTRL-64, `-ub 512`, empty context) |
| `Devstral-Small-2-24B` `IQ4_XS` | `1,659 MiB` | `1,360 MiB` | Conditional: only `299 MiB` left for compute buffers. Loads: `1,510 MiB` available with flash attention on, `887 MiB` off, below the budget (LTRL-64, `-ub 512`, empty context) |
| `Qwen3-Coder-30B` `UD-IQ3_XXS` | `1,592 MiB` | `816 MiB` | **Fits.** With the primary's `q8_0` K and `f16` V cache, KV is `1,176 MiB` (`408` + `768`), leaving `416 MiB` for compute buffers. Measured on 2026-12-19 on the pinned build with `--flash-attn off -ub 128`: `1,597 MiB` available right after loading, falling to `1,339 MiB` at 14,300 tokens of context, with no daemon or sandbox running. The fall is the attention-score buffer that flash attention off needs (§4.1 item 1), committed as the context fills; at a full `16,384` about `1,300 MiB` stays available. The `UD-Q3_K_XL` file fits only with a `q4_0` V cache and `-ub 256`, at `1,167–1,256 MiB`, the budget's edge. Passed onboarding at `16,384` with flash attention off and `-ub 128` (`13,787 MiB` peak RSS) and at `24,576` with flash attention on and `-ub 512` (`13,682 MiB` peak RSS) |
| `GLM-4.7-Flash` `UD-Q3_K_XL` | `697 MiB` | `449 MiB` | **Fits at `16,384`.** Passed onboarding with flash attention on, `q8_0` K and V and `-ub 512` (`13,796 MiB` peak RSS); failed at `24,576` (`MemAvailable` fell to `292 MiB`, limit `300`); flash attention off rejected by arithmetic at both `24,576` (`−808 MiB`) and `16,384` (`−305 MiB`). Loads: `1,400 MiB` available with flash attention on and `q8_0` K and V; with flash attention off it needs `f16` K and V (§4.1 item 1) and leaves `1,011 MiB`, below the budget (LTRL-64, `-ub 512`, empty context) |
| `GLM-4.7-Flash` `UD-IQ3_XXS` | `1,536 MiB` | `449 MiB` | Fits by arithmetic: `1,087 MiB` left for compute buffers. Staged as the fallback for the `UD-Q3_K_XL` file (not needed, because `UD-Q3_K_XL` passed onboarding at `16,384`). Loads: `2,183 MiB` available with flash attention on and `q8_0` K and V, `1,819 MiB` with flash attention off and `f16` K and V (LTRL-64, `-ub 512`, empty context); not yet probed at a full context. Its template prefills `<think>`, so it needs the client-side think budget (§4.4) |

**MLA models depend on the converter.** A `deepseek2` file with the keys `attention.key_length_mla` and `attention.value_length_mla` (GLM) caches only the compressed `K`, `576` values per layer and token. A file without them caches full `K` and `V`: `5,120` values per layer for `DeepSeek-Coder-V2-Lite`, whose published `Q4_K_M` is such a file. The same model converted again with the current converter needs only `258 MiB` at `16,384`.

`lr model onboard` does this arithmetic from the GGUF metadata first and rejects a model that cannot fit without loading it. Both `UD-IQ3_XXS` files (`11.97 GiB` for Qwen3-Coder, `12.02 GiB` for GLM) were staged on 2026-12-19. On the pinned build the Qwen3-Coder `UD-IQ3_XXS` file scored `64/87`, against `63/87` for the larger `UD-Q3_K_XL` (benchmark table below), so its lower precision cost nothing measurable there; `evals/` still decides.

**Chosen models (user decision, 2026-12-19):** `Qwen3-Coder-30B` is the **primary** model, as the `UD-IQ3_XXS` file with flash attention off, a `q8_0` K and `f16` V cache and `-ub 128` (§4.1), and `gpt-oss-coder` is the **escalation secondary** (§8.6). Both chosen models (and `GLM-4.7-Flash` `UD-Q3_K_XL`) passed Layer 1 onboarding on `lenovo-llm` (LTRL-97), and the chosen roles (LTRL-265) are active: `qwen3-coder-30b-speed` as primary and `gpt-oss-coder-accuracy` as escalation secondary. Whether the secondary may use more memory than this budget is an open decision for the user (LTRL-233). `DeepSeek-Coder-V2-Lite` fits at `16,384` and is the fallback if the primary fails onboarding. `Ling-Coder-lite` has the widest headroom, but its trained context is `4,096`, so it can be onboarded only with `--allow-small-ctx`, for evaluation. `gpt-oss-coder` scored highest in the four-model run below. Right after loading in Ollama at `16,384` context it left about `1.4 GiB` available. Over the 8-hour run, though, available memory fell to `99 MiB` and up to `1,094 MiB` went to swap, with no `lightraild` or sandbox running, so as run in Ollama it does not fit the `1,172 MiB` this budget expects. Under the pinned `llama-server`, though, it fits with about `200 MiB` more room than the primary at every step (Question 4, above) and passed onboarding at `24,576` context with `13,711 MiB` peak RSS (within the `13,845 MiB` budget); whether that settles LTRL-233 is still the user's decision. Every conditional model stays only if onboarding proves that it fits at `min_ctx` (default `16,384`) with a `768 MiB` test process running at the same time. `--allow-small-ctx` onboards a model below `min_ctx` for evaluation only, and `lr model activate` refuses such a profile.

The GGUFs below are staged in `/var/lib/lightrail/models/`, and `manifest.json` there records each file's SHA-256 (checked again on 2026-12-19). `gpt-oss-coder` is not a separate file: it is the `gpt-oss:20b` weights with the user's Ollama settings (temperature `0.2`, top_p `0.95`, top_k `40`, repeat penalty `1.1` over the last `128` tokens, no system prompt), which LightRail applies as sampling settings. The weights were copied out of Ollama as `gpt-oss-20b-mxfp4.gguf`. The file loads in the pinned `llama-server`, but it carries **no chat template**, because Ollama keeps templates outside the GGUF, so `llama-server` falls back to a generic ChatML template (LTRL-64). LightRail renders Harmony itself as token IDs (§4.1 item 4), so the file works for LightRail, as every Layer 0 run showed. Anything that relies on `llama-server`'s own template, such as `/v1/chat/completions` against it directly or `--jinja` reasoning parsing, needs `ggml-org/gpt-oss-20b-GGUF` or `--chat-template-file`.

| Staged GGUF File | Architecture (Total / Active) | Disk Size | Target `q8_0` Context | CPU Speed (gen / prefill tok/s) | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`gpt-oss-20b-mxfp4.gguf`** *(copied from Ollama's `gpt-oss:20b`)* | MoE (`20.9B` / **`3.6B`**) | `12.85 GiB` (`MXFP4`) | `24,576` | **Measured `6.0 / 17.6`** heat-soaked onboarding warm rates (`-t 8 -tb 8`, flash attention on, `q8_0` K/V, `-ub 512`, `ngram-mod 8/16`, `84.9 s/turn` at `1,500`; `none`: `100.9 s` at `1,500`, `191.1 s` at `12,000`; `12.7 tok/s` cold prefill over `24,480` tokens, LTRL-97). Layer 0: `5.74 / 17.9` under ACT's grammar and think budget (Question 5); falls to about `2.2 / 11.0` at `16,100` tokens of context (Question 4). Under Ollama: `6.15 / 18.36` as `gpt-oss-coder` (`16,384` ctx, 87 problems) and `5.28 / 16.83` with Ollama's defaults at `8,192` ctx | **Escalation secondary** (§8.6) as `gpt-oss-coder-accuracy` (active; `-speed` and `-accuracy` share this cell, `13,711 MiB` peak RSS, `swa_full = 0`). Highest measured quality: `66/87`. Swaps at `16,384` in Ollama (see above), but fits under the pinned `llama-server` (`13,609 MiB` at `16,384` in Question 4; `13,711 MiB` at `24,576` in onboarding). Needs the think-cap. Uses sliding-window attention. Also the evaluation baseline with default settings. |
| **`DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`** | MoE (`15.7B` / **`2.4B`**) | `9.65 GiB` | `16,384`, `24,576` *(conditional)* | **Measured `13.29 / 27.57`** (16,384 ctx, `q8_0` KV) | Fallback primary; refused at onboarding for unsupported chat format until a renderer exists. Fewest active parameters, but the lowest score of the four in the 87-problem run (`55/87`). |
| **`Ling-Coder-lite.i1-Q4_K_M.gguf`** | MoE (`16.8B` / **`2.75B`**) | `10.41 GiB` | `4,096` *(trained limit, below `min_ctx`)* | **Measured `13.14 / 27.67`** (`f16` KV) | Refused at onboarding for unsupported chat format until a renderer exists (and below `min_ctx` at `4,096`). Tied for second (`63/87`) and the fastest. |
| **`gemma-4-26B-A4B-it-UD-IQ4_XS.gguf`** | MoE (`26B` / **`4.0B`**) | `12.66 GiB` | `16,384` *(conditional)* | `5.4` gen on a 64-token reply, empty context, not heat-soaked (LTRL-64); prefill not measured | Larger general MoE at 4-bit; refused at onboarding for unsupported chat format until a renderer exists. |
| **`Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf`** | MoE (`30.5B` / **`3.3B`**) | `11.97 GiB` | `16,384` (speed) / `24,576` (accuracy) | **Measured `6.2 / 15.8`** (`qwen3-coder-30b-speed`, `ngram-mod 8/16`, `94.9 s/turn` at `1,500`; `none`: `110.1 s` at `1,500`, `236.5 s` at `12,000`; `9.2 tok/s` cold prefill over `16,288` tokens) and **`5.5 / 22.2`** (`qwen3-coder-30b-accuracy`, `ngram-mod`, `91.9 s/turn` at `1,500`; `none`: `113.1 s` at `1,500`, `368.0 s` at `12,000`; `8.0 tok/s` cold prefill over `24,480` tokens) in heat-soaked onboarding (LTRL-97). Earlier runs: `5.81 / 19.98` on the 87 short problems (pinned build, flash attention on, `q8_0` KV); `5.32 / 16.8` heat-soaked under ACT's edit grammar (Question 5), and `5.2` falling to `2.2` generation and `18.4` to `6.4` prefill between `1,300` and `14,300` tokens of context (see below) | **Primary** (`qwen3-coder-30b-speed`, active, `13,787 MiB` peak RSS; `qwen3-coder-30b-accuracy` stored at `24,576`, `13,682 MiB` peak RSS). Non-thinking agentic coder; primary runs with flash attention off, `q8_0` K, `f16` V and `-ub 128`. Scored `64/87` with flash attention on and `62/87` with these settings (`UD-Q3_K_XL`: `63/87`). At least `1,333 MiB` available at `14,300` tokens of context. |
| **`GLM-4.7-Flash-UD-Q3_K_XL.gguf`** | MoE (`30B` / **`3.0B`**) | `12.84 GiB` | `16,384` | **Measured `4.3 / 14.1`** heat-soaked onboarding warm rates (`-t 5 -tb 8`, flash attention on, `q8_0` K/V, `-ub 512`, `spec none`, `130.4 s/turn` at `1,500`, `525.1 s/turn` at `12,000`; `5.4 tok/s` cold prefill over `16,288` tokens; prompt rate and `-ub` provisional from run 3 before LTRL-274 prompt padding, though `-ub 512` beat `256` and `128` at both depths; LTRL-97). LTRL-64 empty-context: `11.4` gen flash attention on (`9.6` off, `f16` K/V); `6.2` / `6.7` for `UD-IQ3_XXS` | Onboarded, no active role (`glm-4.7-flash-speed` and `glm-4.7-flash-accuracy` share the `16,384` cell, `13,796 MiB` peak RSS, `client_budget = 1`). Tool-use MoE; thinks first (§4.4). Fallback `GLM-4.7-Flash-UD-IQ3_XXS.gguf` (`12.02 GiB`, staged) was not needed. |
| **`Devstral-Small-2-24B-Instruct-2512-IQ4_XS.gguf`** | Dense (`24B`) | `11.90 GiB` | `16,384` *(conditional)* | `1.6` gen on a 64-token reply, empty context (LTRL-64): at depth a 40-turn run would take many hours | Dense control; refused at onboarding for unsupported chat format until a renderer exists. With flash attention off it leaves `887 MiB`, below the budget. |
| **`qwen2.5-coder-0.5b-instruct-q8_0.gguf`** | Dense draft (`0.5B`) | `0.63 GiB` | *(unused / reserved)* | `50.6` gen alone (LTRL-64) | Refused at onboarding (`no setting produced valid edits`, LTRL-96). None of the onboarded targets in this matrix share Qwen2.5's vocabulary; kept unused unless a vocabulary-compatible Qwen2.5 target is staged. |

**Onboarding results (LTRL-97, 2026-12-22 to 2026-12-23):** all three staged models with supported chat formats passed Layer 1 onboarding on `lenovo-llm` at `15 W` and produced the six profiles below:

| Profile | Ctx | Threads (`-t`/`-tb`) | KV / FA / `-ub` | Spec | Peak RSS | Warm `gen / prompt` tok/s | Edit turn `1,500 / 12,000` (`none`) | Edit turn `1,500` (picked spec) | Role |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `qwen3-coder-30b-speed` | `16,384` | `8 / 8` | `q8_0` K, `f16` V, FA off, `-ub 128` | `ngram-mod 8/16` | `13,787 MiB` | `6.2 / 15.8` | `110.1 s / 236.5 s` | `94.9 s` (`−14%`) | **Primary (active)** |
| `qwen3-coder-30b-accuracy` | `24,576` | `8 / 8` | `q8_0` K/V, FA on, `-ub 512` | `ngram-mod` (`48/64`) | `13,682 MiB` | `5.5 / 22.2` | `113.1 s / 368.0 s` | `91.9 s` (`−19%`) | Stored |
| `gpt-oss-coder-accuracy` | `24,576` | `8 / 8` | `q8_0` K/V, FA on, `-ub 512`, `swa_full = 0` | `ngram-mod 8/16` | `13,711 MiB` | `6.0 / 17.6` | `100.9 s / 191.1 s` | `84.9 s` (`−16%`) | **Secondary** |
| `gpt-oss-coder-speed` | `24,576` | `8 / 8` | `q8_0` K/V, FA on, `-ub 512`, `swa_full = 0` | `ngram-mod 8/16` | `13,711 MiB` | `6.0 / 17.6` | `100.9 s / 191.1 s` | `84.9 s` (`−16%`) | Stored (same cell) |
| `glm-4.7-flash-speed` | `16,384` | `5 / 8` | `q8_0` K/V, FA on, `-ub 512`, `client_budget = 1` | `none` | `13,796 MiB` | `4.3 / 14.1` | `130.4 s / 525.1 s` | `130.4 s` | Stored (unassigned) |
| `glm-4.7-flash-accuracy` | `16,384` | `5 / 8` | `q8_0` K/V, FA on, `-ub 512`, `client_budget = 1` | `none` | `13,796 MiB` | `4.3 / 14.1` | `130.4 s / 525.1 s` | `130.4 s` | Stored (same cell) |

- **Refused staged models:** `DeepSeek-Coder-V2-Lite`, `gemma-4-26B`, `Devstral-Small-2-24B` and `Ling-Coder-lite` are refused for unsupported chat format until a renderer exists (`Ling-Coder-lite` is also below `min_ctx` at `4,096`); `qwen2.5-coder-0.5b` was refused with `no setting produced valid edits` (LTRL-96).
- **Methodology:** `Qwen3-Coder` comes from run 6 (with LTRL-273 sampling, LTRL-274 512-token prompt padding and LTRL-276 one-bad-edit tolerance; `VmHWM` `13,788` / `13,683 MiB` in the fit probe log, `13,787` / `13,682 MiB` stored in `state.db`). `gpt-oss-coder` comes from run 4 (with LTRL-272 recipient header, LTRL-273 and LTRL-274). `GLM-4.7-Flash` comes from run 3 (with LTRL-273, before LTRL-274 padded the timed prompt to `512` tokens, so its prompt rate and `-ub` pick are provisional, though `-ub 512` beat `256` and `128` at both depths).

**Speed falls as the context fills.** On 2026-12-19 the pinned build ran a 10-turn code-review conversation (the spike harness's `-context` mode) to about 14,300 tokens, at `15 W` with `-t 8 -tb 8`. Each turn added about 1,400 tokens of a repository file and generated up to 512 tokens. Values are prefill / generation tok/s for the turn that reached that context:

| Context (tokens) | `Qwen3-Coder-30B` `UD-Q3_K_XL`: flash attention on, `q8_0` K, `q4_0` V, `-ub 256` | `Qwen3-Coder-30B` `UD-IQ3_XXS`: flash attention off, `q8_0` K, `f16` V, `-ub 128` |
| ---: | ---: | ---: |
| `~1,300` | `24.3 / 6.7` | `18.4 / 5.2` |
| `~3,200` | `17.1 / 4.5` | `14.0 / 4.4` |
| `~5,300` | `13.6 / 3.2` | `11.7 / 3.7` |
| `~8,500` | `10.2 / 2.2` | `9.2 / 3.0` |
| `~11,800` | `8.1 / 1.5` | `7.4 / 2.5` |
| `~14,300` | `7.0 / 1.3` | `6.4 / 2.2` |
| Whole conversation | `50 min`, lowest available `1,167 MiB` | `43 min`, lowest available `1,333 MiB` |

Every turn re-read only its new tokens. Question 4's fill reached about 16,100 tokens: there the primary ran at `5.6 / 2.0` and `gpt-oss` (flash attention on) at `11.0 / 2.2`. Above about 4,000 tokens the primary's settings are faster than flash attention on for Qwen, and most of an agent run is spent there. The run-time estimates in §4.3 assume flat rates, so budgets must use rates measured at the depth each phase runs at. (Earlier, under Ollama's bundled `llama-server` with flash attention on, one long prompt's prefill fell from `15.3` to about `2.5` tok/s over 10,240 tokens.)

**Power limit.** The firmware holds the CPU to `15 W` sustained (the `intel-rapl-mmio` long-term limit; the `25 W` MSR limit does not apply), so under load it runs at about 2.1–2.2 GHz and 71–79 °C. On 2026-12-19 a `20 W` limit gave about `9%` more speed, but the package passed `92 °C` within a minute, above the `86 °C` pause threshold (§9.4). `15 W` stays; every speed in this section is at `15 W`. A retry with better cooling is LTRL-248.

**Four-model benchmark (2026-12-17, 87 Python problems per model):** HumanEval+ (30), MBPP+ (30), LiveCodeBench v6 (24: 6 easy, 10 medium, 8 hard) and three original tasks (10 tests each). Each model used its publisher's sampling settings (seed `1`) and had at most `8,192` output tokens and `35` minutes per problem. Answers were graded in a sandbox on the Pi.

| Model | Backend and settings | Total | HumanEval+ | MBPP+ | LiveCodeBench easy / medium / hard | Original 3 (tests) | Gen / prefill tok/s (median) | Run time | Lowest available RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-oss-coder:latest` | Ollama, its own Modelfile, `16,384` ctx | **`66/87`** | `25/30` | **`25/30`** | **`6/6` · `6/10` · `2/8`** | `2/3` (`28/30`) | `6.15 / 18.36` | `7.9 h` | `99 MiB`, `1,094 MiB` swapped |
| `Qwen3-Coder-30B` `UD-Q3_K_XL` | llama-server, `16,384` ctx, `q8_0` KV | `63/87` | **`28/30`** | `23/30` | `6/6` · `3/10` · `1/8` | `2/3` (**`29/30`**) | `9.86 / 23.30` | `3.8 h` | `940 MiB` |
| `Qwen3-Coder-30B` `UD-IQ3_XXS` *(2026-12-19)* | pinned llama-server, `16,384` ctx, `q8_0` KV, flash attention on | `64/87` | **`28/30`** | `23/30` | `6/6` · `4/10` · `1/8` | `2/3` (`25/30`) | `5.81 / 19.98` | `5.3 h` | `1,843 MiB` |
| `Qwen3-Coder-30B` `UD-IQ3_XXS` *(2026-12-20, primary's settings)* | pinned llama-server, `16,384` ctx, `q8_0` K, `f16` V, flash attention off, `-ub 128` | `62/87` | **`28/30`** | `23/30` | `6/6` · `3/10` · `1/8` | `1/3` (`24/30`) | `5.91 / 18.3` | `4.5 h` | `1,546 MiB` |
| `Qwen3-Coder-30B` `UD-Q3_K_XL` *(2026-12-19)* | pinned llama-server, `16,384` ctx, `q8_0` K, `q4_0` V, `-ub 256` | `63/87` | **`28/30`** | `23/30` | `5/6` · `3/10` · `2/8` | `2/3` (`26/30`) | `9.75 / 24.76` | `3.7 h` | `1,181 MiB` |
| `Ling-Coder-lite` `Q4_K_M` | llama-server, `4,096` effective ctx, `f16` KV, greedy | `63/87` | `27/30` | **`25/30`** | `5/6` · `3/10` · `1/8` | `2/3` (`24/30`) | `13.14 / 27.67` | **`0.75 h`** | `3,443 MiB` |
| `DeepSeek-Coder-V2-Lite` `Q4_K_M` | llama-server, `16,384` ctx, `q8_0` KV | `55/87` | `24/30` | `22/30` | `5/6` · `3/10` · `1/8` | `0/3` (`19/30`) | **`13.29 / 27.57`** | `0.9 h` | `2,793 MiB` |

- `gpt-oss-coder`'s lead comes from the harder LiveCodeBench problems: `8` medium and hard solved, against `4` for each of the others. On HumanEval+ and MBPP+ it is no better.
- Seven `gpt-oss-coder` problems (two medium, five hard) used all `8,192` output tokens, taking about `31` minutes each. None of them passed. Its median answer included `1,452` characters of thinking. The other three models do not think.
- No model passed the original `config_parser` task. `Ling-Coder-lite`'s prompts stayed under `1,600` tokens, so its `4,096` limit did not affect this run.
- The CPU package peaked at `77 °C`.

**Earlier results (2026-12-16, three Python tasks, 30 tests):**

| Model | Settings | Passed | Gen / prefill tok/s |
| :--- | :--- | ---: | ---: |
| `gpt-oss-coder:latest` | Ollama, its own settings, `16,384` ctx | **`28/30`** | `5.31 / 16.98` |
| `DeepSeek-Coder-V2-Lite` | Ollama's `llama-server`, `12,288` ctx, `q8_0` KV | `21/30` | `11.3 / 26.5` |
| `gpt-oss-coder:latest` | Ollama, `8,192` ctx, 3,072-token output cap | `20/30` | `5.36 / 17.06` |
| `gpt-oss:20b` | Ollama, `8,192` ctx, 3,072-token output cap | `17/30` | `5.28 / 16.83` |
| `qwen3.5:9b` | Ollama, `8,192` ctx, 3,072-token output cap | `17/30` | `4.17 / 14.29` |

The two `gpt-oss-coder` rows differ mainly in one task, which ran out of output tokens while thinking under the cap and scored `0/10`, then scored `8/10` without it. Output limits therefore change the ranking, and models must be compared under LightRail's own budgets (§4.4).

Neither run is enough to choose a default model; that waits for `lr model eval` on the starter set (§13). Each problem was run once, with one seed. The 2026-12-17 llama-server rows used the binary bundled with Ollama, not the pinned build. The two rows dated 2026-12-19 used the pinned build at `15 W` with `-t 8 -tb 8` and the same problems, sampling and limits. The row dated 2026-12-20 scored the primary's own setting (flash attention off, `f16` V, `-ub 128`) with the same problems, sampling, seed and limits. It differs from the flash-attention row on 4 problems (1 gained, 3 lost: one LiveCodeBench medium, one MBPP+, one original task at `9/10` tests), which is within the noise of a single seed, since a different attention kernel changes which tokens get sampled. None of these runs followed the §4.3 onboarding procedure. A first `llama-server` run on 2026-12-16 also covered `gemma-4-26B`, `GLM-4.7-Flash` and `Devstral-Small-2-24B`, but its results were lost. The Layer 0 load check (LTRL-64, `spike/load_check.md`) loaded every staged file on the pinned build and timed one short reply, and onboarding (LTRL-97, above) has now replaced those with heat-soaked rates for the three models with supported chat formats (`Qwen3-Coder`, `gpt-oss-coder`, `GLM-4.7-Flash`). The four unsupported-format models remain unmeasured until chat renderers exist, and coding quality under LightRail's agent loop still waits for `lr model eval` (§13). No budget may be derived from an estimate or a preliminary result.

### 4.3 Automated Hardware & Model Onboarding (`lr model onboard` / `lr model tune` / `lr model eval`)
1. **RAM Fit Probe**: First applies the KV arithmetic in §4.2 and rejects a model that cannot fit. Then loads the model at the candidate `ctx` (for each cache setting item 2 will compare: quantized KV with `--flash-attn on`, and a `q8_0` K and `f16` V cache with `--flash-attn off`; falling back to `f16` KV if required by architecture; a setting that fails the probe is dropped; and enabling `--swa-full` if an SWA model needs it to pass Zone 1 KV restore without re-prefill), fills the context, then runs a standalone `768 MiB` memory-touching helper process inside the `sandbox/` cgroup (cgroups are built in Layer 1; no Layer 2 workspace/bwrap dependency). Because the host has swap for `system.slice` daemons outside `lightrail.slice` (a `4 GiB` `/swapfile` at install; `15 GiB` in total in the 2026-12-16 benchmark logs) while `lightraild.service` sets `MemorySwapMax=0`, the probe checks **cgroup-scoped** metrics on `lightraild.service` and `llama/` (`memory.swap.current == 0`, no sustained `pgmajfault` growth in `llama/memory.stat`, `memory.events` `oom == 0` / `oom_kill == 0`, and PSI `full avg10 < 10`) plus host `MemAvailable >= mem_crit_mib` while the helper holds its full `768 MiB`, avoiding false rejections from unrelated OS background paging. The model's own footprint is `llama/memory.stat` `anon` (or `llama-server`'s `VmRSS`/`VmHWM`), **not** `llama/memory.current` or `memory.peak`: with `--load-mode none` the GGUF also sits in the page cache charged to `llama/` (about `1.2 GiB` after load in Question 4), which is clean, reclaimable, and already counted in `MemAvailable`. Most of the KV cache is committed at load (RSS grew only `126–287 MiB` while filling the context), but only a filled context gives the true peak. `gpt-oss` passed Zone 1 restore without `--swa-full` (Question 2), so its profile keeps `swa_full = 0`. Steps `ctx` down (`24576 -> 16384`) until it passes or falls below `min_ctx` (default `16,384`), at which point the model is rejected. Only `--allow-small-ctx` continues to `12288 -> 8192`, and the resulting profile is marked `eval_only`. (a model trained on fewer than `8,192` tokens is tried at its trained context). How the probe picks what to load (`internal/tuner/onboard.go`):
   * **Order.** Quantized K and V (`q8_0`) with flash attention on, then `q8_0` K and `f16` V with it off (`f16` K and V for an MLA model). `f16` K and V with flash attention on is the fallback, tried only if neither passes. Each setting steps down `ctx` on its own, and every setting that passed at `min_ctx` or above goes on to item 2 at its own largest `ctx` (user decision, LTRL-265), so a faster setting that fits only a smaller context is still compared: on `Qwen3-Coder` `UD-IQ3_XXS`, flash attention on passes at `24,576` and the primary's flash-attention-off setting only at `16,384`. Below `min_ctx` (`--allow-small-ctx`) only the settings at the largest `ctx` go on. A profile's `ctx_size` is its chosen setting's `ctx`.
   * **`-ub`.** Compute buffers grow with `-ub`, so a setting that passes at one `-ub` passes at every smaller one. A flash-attention-off setting loads at the largest `-ub` of `512`, `256` and `128` that the arithmetic leaves room for, and a flash-attention-on setting at `512`; item 2 searches only `-ub` values at or below the probed one.
   * **Arithmetic first.** A setting and `ctx` the arithmetic rejects are not loaded; the rejection names `kv_arithmetic`. A failed load or fill names `load` or `fill`, and a failed hold names the metric: `unit_swap`, `llama_swap`, `llama_pgmajfault` (the watchdog's thrashing rule, §9.4), `oom`, `psi_full_avg10`, `mem_available`, or `helper` (the helper did not hold its whole limit).
   * **The fill and the hold.** The context is filled to `ctx` less 112 tokens with code-like text that never repeats, so no cache makes it cheaper, then the helper holds its `768 MiB` for 60 seconds while samples are taken every 250 ms and one 32-token generation runs at full context. The helper is the onboarding binary itself, re-run with `LIGHTRAIL_MEMHOLD_MIB` set.
2. **Throughput Matrix Search (`autotune.go`)**: Runs a fixed 512-token code prefill + two Go/Python edit actions, one that mostly copies the prompt (a rename whose old and new blocks are a whole function) and one that writes new code (a new test file), each with up to `1,024` action tokens, **with active phase GBNF grammar + reasoning-budget fields**. Agent edit turns in Question 5 were `145–607` tokens, so a fixed 256-token generation is too short, and speculation's gain depends on how much output copies the prompt (`+13%` versus `0%`). Each cell is repeated at least 3 times and the two edits are weighted as agent turns are. The search covers:
   * Generation threads `-t ∈ {4, 5, 6, 8}`.
   * Batch prefill threads `-tb ∈ {4, 6, 8}`.
   * Flash attention `on` (quantized V) or `off` (`f16` V), and `-ub ∈ {128, 256, 512}`, among the settings that passed item 1. These are timed **at two context depths, about 1,500 and 12,000 tokens**, because flash attention's cost grows with depth on this CPU (§4.1) and short prompts alone pick the wrong setting.
   * Speculative mode `∈ {none, ngram-simple, ngram-mod (draft 48–64, the default), ngram-mod with --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16, draft-simple if a vocab-compatible draft fits}`. A mode is enabled only if its weighted mean beats `none` by at least `5%`; otherwise the profile keeps `none`. The draft flags are stored with the mode (`spec_ngram_mod_n_min`, `spec_ngram_mod_n_max`). `ngram-cache` is left out: in Question 5 it was the slowest mode on both models (`−38%` and `−17%`). Expected results on this host, confirmed by hand on 2026-12-20 (§4.2): `none` for `Qwen3-Coder` (`ngram-mod` 8/16 lost `3%`), and `ngram-mod` 8/16 for `gpt-oss` (`+6%` in two separate runs).
   * **Heat-soak first**: at least 5 minutes of load before timing. In the host stress test the CPU fell from about 3.6 GHz to 2.1–2.4 GHz within 15–30 s, so cold numbers overstate 24/7 speed.
   * **The search is coordinate-wise, not the full product** (the product is over 200 cells, at minutes each). It fixes `-t` first, with item 1's setting and `-tb 8`; then `-tb` with that `-t`; then each passing cache setting, at its own `ctx`, and `-ub` (never above the `-ub` item 1 probed for it), scored by the mean over both depths; then the speculative mode at the shallow depth with everything else fixed. Each step keeps the previous steps' choices. Every restart of `llama-server` is followed by 1 more minute of load before timing.
   * **Sampling is the model's own (LTRL-273).** The checks and the timed edits use the sampling LightRail runs the model with, never `llama-server`'s defaults (temperature `0.8`): `gpt-oss-coder`'s settings in §4.2; for `Qwen3-Coder`, temperature `0.7`, top_p `0.8`, top_k `20`, repeat penalty `1.05`; for GLM, temperature `0.7`, top_p `1.0`. Seeds are fixed and the same for every cell, so cells differ by their settings and not by luck.
   * **Only new tokens are timed, 512 of them (LTRL-274).** The part that changes between edit turns (a request number, more filler, the file and the request) is padded to 512 tokens, enough to fill the largest `-ub`. Before each edit turn, the search reads the part of the prompt that does not change (system message and filler) in its own untimed request. Without it a sliding-window model re-read its whole prompt on every edit when `-ub` was `256` or `128`: it can go back only to a context checkpoint, and the pin takes them `-ub + 4` and `4` tokens before a prompt's end, inside the part that changes. That averages in the fast shallow tokens, so small batches looked faster than they are. The search runs `llama-server` with `--ctx-checkpoints 3`, so the checkpoint at the end of the filler outlives the two each edit turn adds. A turn that still evaluates more than twice the 512 tokens does not count for prompt speed, and a cell with no other prompt speed is refused.
   * **One bad edit is allowed (user decision, LTRL-275).** A cell is refused when two or more of its edits at one depth are wrong, not for a single one: at the model's own temperature one wrong edit is often chance (4 of 13 cells had one in a `Qwen3-Coder` run on 2026-12-23, and it kept flash attention off from being timed deep). Only good edits count for a cell's speeds, and each bad one is logged.
   * **Two tunings from one search (user decision, LTRL-265).** The cache step keeps two cells from the same timings: **speed**, the fastest valid cell over every passing setting, and **accuracy**, the fastest valid cell at the largest `ctx` any valid cell has (more room before a run must compact; on the 87-problem benchmark the cache settings did not change correctness, `62/87` against `64/87`). The speculative step then runs for each; when both are the same cell it runs once. Onboarding stores both in one transaction, as the `<id>-speed` and `<id>-accuracy` profiles (`model_profiles.tuning` says which), even when they are the same cell, and a role uses whichever `lr model activate` names (§8.6). Each has its own `ctx_size`, cache setting, `swa_full` and `peak_rss_mib`; `lr model tune` re-tunes one profile at its stored context and keeps its tuning. The chosen roles are `Qwen3-Coder`'s speed tuning as the primary and `gpt-oss-coder`'s accuracy tuning as the secondary.
   * **Scoring.** A cell's score is the time of a weighted agent turn, `Σ weight × (512 / prompt_tps + 400 / gen_tps)`, over each task's median rates, with weights `0.5` and `0.5`. A cell counts only if every action parsed and was a correct edit (the rename's `old_block` occurs once in the file and the new block is renamed; the new test is a created `_test.go` file). A cell that `llama-server` refuses to start, or whose action fails, is a failed cell and is skipped; a cache cell that fails at the shallow depth is not timed at the deep one. Each tuning's cell settings and its mean rates are written to its profile (`avg_gen_tps`, `avg_prompt_tps`, `tuned_at`).
3. **Capability & Profile Registration**: Records the model's reasoning start/end sequences, verifies grammar adherence and token-ID prompt-cache reuse (and tests Zone 1 KV save/restore on SWA/hybrid architectures), and stores a `ModelProfile` row in Layer 1. It also:
   * **Scans for special-token leaks.** Every special token's text (every token type other than normal and byte, read from the GGUF) is passed through `SafeTokenizer` (§4.1 item 4), alone and inside ordinary text. The profile is refused if any special ID comes out. Special sets differ by model (`gpt-oss` has 1,090, `Qwen3-Coder` 293), and which tokens leak depends on the `llama.cpp` build, so the scan repeats whenever the pin moves.
   * **Checks the think-cap profile (§4.4).** `thinkcap.go`'s end-tag rule; whether every answer header the model writes in a set of probe turns contains a trigger that is also an end tag; and whether the model generates its own `reasoning_budget_start_tag`. A thinking model that emits no start tag within 16 tokens on repeated probes (its chat template prefills it, as `GLM-4.7-Flash`'s does) is marked `client_budget = 1`.
   * **Records the per-phase caps (§8)** as the profile's `phase_caps_json` defaults.
   * **How the checks run (`capability.go`).** They run against `llama-server` once for each setting item 1 passed, at that setting and its `ctx`, because cache reuse, rewind and restore depend on the cache setting. In this order, the first failure refuses the setting with what was measured; a refused setting is left out of item 2, and the model is refused only if every setting is:
     1. **Chat format.** LightRail renders every prompt itself, so it needs the model's format: Harmony for the `gpt-oss` architecture (its file has no template), the GLM format for a template that starts with `[gMASK]`, and ChatML for one with `<|im_start|>`. A model in any other format (`DeepSeek-Coder-V2-Lite`, `gemma-4`, `Devstral`, `Ling-Coder-lite`) is refused until a renderer is added. A template with a `<think>` block marks a thinking candidate.
     2. **Think profile.** `gpt-oss` gets §4.4's Harmony row. A thinking candidate gets 3 free start-tag probes of 16 tokens: if none writes `<think>`, it gets the `client_budget` row, otherwise the plain `<think>` row. Any other model is non-thinking. The profile must pass `thinkcap.go`'s checks.
     3. **Leak scan**, as above.
     4. **Probe conversation:** 10 ACT turns, at ACT's think cap and at most `1,024` action tokens, with a mix of reads, searches, edits and `ready_to_verify`. Every action must parse. In a lazy profile, a natural (not forced, not guard-retried) answer whose header does not arm the grammar refuses the model. Before each turn after the first, a prefill-only request (`n_predict: 1`) must evaluate at most the appended tokens plus `32`. The prefill-only request is used because a `client_budget` turn's first request is stopped by the client and reports no timings.
     5. **Rewind:** the last pre-turn prompt plus a truncation notice may evaluate at most the notice plus `32`. GLM's notice is a user message (`<|user|>` notice `<|assistant|>`), because the next message closes a GLM message.
     6. **Zone 1 restore:** Zone 1 is saved after a prefill-only request, another prompt takes the slot, Zone 1 is restored, and a compaction-like message is appended. The next request may evaluate at most `2` tokens more than those after the restored ones. If a sliding-window model fails, the check is repeated once with `--swa-full`, and `swa_full = 1` is stored only if that passes.

     `lr model onboard` runs these checks right after item 1 and before item 2's search: the search's edit turns need the think profile, and a model the checks refuse should not cost hours of tuning first. A chat format LightRail cannot render is refused before item 1. The row is written once item 2 has also run. Onboarding a model again (for example after the pin moves) replaces every measured column and keeps the model's role. It clears `eval_pass_rate`, which was measured with the old settings.

   From Layer 4 on, `lr model eval` runs the `evals/` suite and records `eval_pass_rate`. Switching models is `lr model activate <id>`, applied between runs. These commands reach the daemon through the loopback-only routes of §11.5.
4. **Budget Derivation**: Computes default run budgets from the measured rates:

```text
turn_s = new_prompt_tokens / prompt_tps + (think_tokens + action_tokens) / gen_tps
run_s  = cold_prefill + max_turns * turn_s + compactions * compaction_prefill + verify time
verify time = baseline run + each VERIFY + the evidence run (§8.2) + baselines for amended commands (§8.3)
```

   `prompt_tps` and `gen_tps` fall with depth, so each term uses the rate measured at the depth where it runs, not the shallow rate. The profile stores its rates at several depths in `rates_json` (item 2), and `internal/tuner/budget.go` sums each turn's tokens at the depths where they fall, compacting whenever the next turn would reach Zone 3. Worked estimate for the primary at `16,384` context, from the Layer 0 rates (§4.2):
   * Zones 0 and 1 hold about 2,700 tokens; the cold prefill takes about 2.6 minutes.
   * A typical non-thinking turn appends 600 prompt tokens and generates 250. Most turns run between 6,600 and 13,800 tokens of depth, where prefill is `7–12` tok/s and generation `2.2–3.7`, so the mean turn takes about **157 s** (at the shallow rates, `16.8` and `5.3`, it would be about 83 s). 40 turns take about 104 minutes.
   * The log is compacted 4 times, each a `3,890`-token block read at about 13 tok/s: about 21 minutes.
   * That is about **128 minutes before any test runs**, more than 7,200 s. The 250-token average output is an assumption; `lr model eval` measures the real one.

   **Default budget (user decision, LTRL-260).** Onboarding derives each profile's defaults from its own rates: `max_turns = 40`, and `max_wall_seconds` = the estimate for 40 standard turns (with the model's mean thinking tokens added to each) plus `1,800 s` for the baseline and verification, rounded up to 15 minutes, and never below **`10,800 s`** (3 hours). The figures in this section are examples. For the primary that gives `10,800 s`, about 52 minutes beyond the model's own time, which the tests and any escalation retry share (§8.6: `max_wall_seconds` covers both attempts).

   The estimate must include every term in `run_s`, not turns alone. Submitting a run that cannot fit returns a warning with the estimate, and the warning is repeated after ORIENT using the measured baseline test time.

### 4.4 Think-Cap (`thinkcap.go`)
Each LLM phase sets `MaxThinkTokens` (`PLAN: 1000`, `ACT: 250`, `DIAGNOSE: 900`, `REVIEW: 250`; `ORIENT` and `VERIFY` run no LLM; chat mode `lightrail-fast` uses `0`) and a separate `MaxActionTokens` (`512`, except `ACT: 2048` and `REVIEW: 768`). These are the **defaults**: a model profile may set its own in `phase_caps_json`, and a task may override them in `budget.phase_caps` (§8, §11.1). `Zone 3` (`2,560` tokens) fits every agent phase at the defaults (`max 250 + 2048 + 32 = 2,330` tokens), and any override is refused at submission if a phase's `MaxThinkTokens + MaxActionTokens + 32` would exceed it. Chat proxy modes like `lightrail-plan` (`1,500` think) size headroom dynamically for the chat request.

`llama-server` enforces the thinking cap inside one request. LightRail does not split thinking and acting into two requests, **except for `client_budget` models** (see the client-side budget rule below). Each `/completion` request sends:

| Field | Value |
| :--- | :--- |
| `reasoning_budget_tokens` | The phase's `MaxThinkTokens` (`-1` only for unconstrained eval baselines) |
| `reasoning_budget_start_tag` | From the model profile |
| `reasoning_budget_end_tags` | From the model profile; the **first** entry is what gets forced |
| `reasoning_budget_message` | `\n[Budget reached: commit to a concrete action now.]` *(MUST be sent non-empty whenever `reasoning_budget_tokens >= 0`; at `e1472722`, `llama-server` builds `reasoning_budget_forced` inside `reasoning_budget_message`'s handler)* |
| `preserved_tokens` | Special-token strings used by start/end/trigger tags (e.g. `["<think>", "</think>"]` or `["<\|start\|>", "<\|end\|>", "<\|channel\|>", "<\|message\|>", "<\|constrain\|>"]`); required by `llama-server` whenever a `WORD` trigger is a single special token (without it the request fails with HTTP 400: `Grammar trigger word should be marked as preserved token`) |
| `grammar`, `grammar_lazy`, `grammar_triggers` | Phase GBNF grammar (`root` begins with the trigger headers when `grammar_lazy: true`) + typed `server_grammar_trigger` objects `[{"type": 1, "value": "<trigger>"}]` (`1 = WORD`, or `0 = TOKEN` with `"token": <id>`); terminates immediately after closing `}` + EOG |
| `n_predict` | `MaxThinkTokens + MaxActionTokens` plus the forced sequence |

Profile values, confirmed in Layer 0 (Question 3b) for `gpt-oss` and the `<think>` family:

| Family | Prompt Ends Before | `reasoning_budget_start_tag` | `reasoning_budget_end_tags` (first is forced) | `grammar_triggers` (`type: 1` `WORD`) & `preserved_tokens` |
| :--- | :--- | :--- | :--- | :--- |
| `<think>` models that generate `<think>` themselves | `<think>` | `<think>` | `["</think>"]` | Trigger: `[{"type": 1, "value": "</think>"}]`<br>Preserved: `["<think>", "</think>"]` |
| `<think>` models whose template prefills `<think>` (`client_budget = 1`, e.g. `GLM-4.7-Flash`) | `<think>` *(prefilled, phase 1)* | *(not sent)* | *(not sent; the client stops at `</think>`)* | *(none; phase 2 uses `grammar_lazy: false`)*<br>Preserved: `["<think>", "</think>"]` |
| `gpt-oss` (Harmony) | `<\|start\|>assistant` | `<\|channel\|>analysis<\|message\|>` | `["<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>", "<\|constrain\|>", "<\|channel\|>commentary to"]` | Triggers: `[{"type": 1, "value": "<\|channel\|>final<\|message\|>"}, {"type": 1, "value": "<\|constrain\|>"}, {"type": 1, "value": "<\|channel\|>commentary to"}]`<br>Preserved: `["<\|start\|>", "<\|end\|>", "<\|channel\|>", "<\|message\|>", "<\|constrain\|>"]` |
| Non-thinking (e.g. the primary, `Qwen3-Coder`) | *(assistant start)* | *(none)* | *(none)* | *(none; `grammar_lazy: false`, active from token 0)* |

How the pinned sampler (`common/reasoning-budget.cpp`, `common/sampling.cpp`) behaves, confirmed by probes in Question 3b:
1. The budget starts counting only when the model **generates** the start tag (or the chat template's `generation_prompt` contains it, which `/completion` cannot set). A start tag prefilled in the prompt never arms it.
2. A lazy grammar is **ignored while the budget is counting**; it does not even see triggers. It applies only when the budget never armed or has ended.
3. The budget ends only on an end-tag match or at the cap.
4. Any end-tag match also ends forcing.
5. When an end tag ends the budget, the whole matched token sequence is replayed into the grammar, so an end tag of several tokens can also be the trigger.

Rules:
* **End Tags Must Not Interrupt the Forced Sequence**: while forcing, the pinned sampler stops as soon as **any** listed end tag matches. If `<|end|>` were also listed for Harmony, forcing would stop right after it and never reach the `final` channel; the model could then open another analysis block, which starts a **fresh** budget. Confirmed in Question 3b: with `<|end|>` added, 0 of 2 forced turns reached the grammar. With only the full sequence listed, a natural `<|end|>` followed by more analysis keeps counting against the same budget. `<|constrain|>` is safe as a second end tag because it is not part of the forced sequence. `thinkcap.go` MUST reject a profile in which any end tag's token sequence matches before the end of the forced sequence (message + first tag).
* **Every Trigger Must Also End the Budget**: by points 2 and 3, a trigger that is not also an end tag (or the end of one) arms the grammar only if the model never started thinking. `gpt-oss` often writes its own answer header as `<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>` or `…<|constrain|>{`, which matches neither the forced sequence nor `<|channel|>final<|message|>`: with that original profile the grammar armed on only 5 of 10 natural answers, and banning `<|constrain|>` made it worse (3 of 10). With `<|constrain|>` as both an end tag and a trigger, it armed on 30 of 30 probes and all 30 turns of three 10-turn conversations. `thinkcap.go` MUST reject a lazy profile with a trigger that is not the suffix of an end tag, and onboarding checks that every answer header seen in its probe turns contains one (§4.3 item 3).
* **A Tool-Call Header Is an Answer Header (LTRL-272)**: on edit turns `gpt-oss` sometimes addresses its answer to an invented tool, `<|channel|>commentary to=repo_browser.edit code<|message|>{…}`, which contains neither `<|constrain|>` nor the `final` header, so the grammar never armed (3 cells of its first tuning run, LTRL-97). `<|channel|>commentary to` is therefore an end tag and a trigger too. It stops before `=`, which the tokenizer may merge with the recipient's name. The recipient is ignored; the grammar still decides the action. Commentary **without** a recipient is not a trigger: the model uses it for a short note before a normal `final` answer, and it counts against the thinking budget.
* **Trigger Replay & GBNF `root` Prefix (Pinned `llama.cpp` Requirement)**: When a lazy grammar activates (`src/llama-grammar.cpp:1737-1767`), `llama-server` **replays the matched trigger token(s) themselves into the grammar sampler** (confirmed: the forced sequence's `<|channel|>final<|message|>` was consumed by `root`). Therefore, whenever `grammar_lazy: true`, `grammar.go` MUST begin `root` with a choice between the profile's trigger headers, followed by optional whitespace and the JSON action object: `root ::= "</think>" ws action` for `<think>` models, and for Harmony
  ```text
  root      ::= ("<|channel|>final<|message|>" | "<|constrain|>" ctype? | "<|channel|>commentary to" recipient) ws action
  ctype     ::= [a-zA-Z]{1,8} "<|message|>"
  recipient ::= "=" [a-zA-Z0-9_.-]{1,64} (" "? "<|constrain|>")? (" "? [a-zA-Z]{1,8})? "<|message|>"
  ```
  `ctype?` accepts every header seen (`<|constrain|>json<|message|>{`, `<|constrain|>{`) and forces a longer one into a short form. When `grammar_lazy: false` (`MaxThinkTokens = 0`, non-thinking models, or phase 2 of a client-side budget), `grammar.go` emits `root ::= ws action`.
* **Trigger & Prefix Alignment**: For `<think>` models and `gpt-oss`, the prompt stops **before** `reasoning_budget_start_tag`, because a prefilled start tag never arms the budget (point 1). Triggering Harmony's lazy grammar on its answer headers also covers the case where `gpt-oss` skips `analysis` and enters `final` directly, although in Question 3b it opened analysis in every probe, even when told not to.
* **Unarmed Start-Tag Guard**: If a thinking model (in a lazy request) emits neither its `reasoning_budget_start_tag` nor **any of its triggers** within the first **16 generated tokens** — leaving both the budget sampler and lazy grammar unarmed — `client.go` aborts the stream early rather than letting it ramble for `n_predict` tokens. A `{` does **not** count: it also appears in unconstrained answers and code blocks. In Question 3b the `{` check caught 4 of 18 unarmed turns, and the start-tag-or-trigger check all 18, with one false positive in 33 probes (a long commentary message before a header, only when analysis was banned), which costs only a retry. A reply that ends within those 16 tokens without arming is treated the same way. The guard retries **once, as a zero-think turn**, and nothing of the abandoned request is kept in the arena. It never retries with the start tag prefilled: by point 1 that arms nothing (`gpt-oss` ran on for 174 and 285 tokens with no cap and no grammar).
* **Client-Side Budget (`client_budget = 1` profiles)**: A model whose chat template prefills `<think>` never generates it, so neither the budget nor the lazy grammar arms (`GLM-4.7-Flash`: 0 of 12 turns). Its turns use two requests:
  1. **Phase 1:** the prompt with `<think>` prefilled, `n_predict = MaxThinkTokens`, no grammar and no reasoning-budget fields. `client.go` stops the stream when `</think>` appears.
  2. If the cap was reached first, the client appends `reasoning_budget_message` and `</think>` itself.
  3. **Phase 2:** the same token array plus phase 1's tokens, with the phase grammar from token 0 (`grammar_lazy: false`) and `n_predict = MaxActionTokens`.
  The append-only prompt holds, so phase 2 evaluates only what the client added (`prompt_n` 14 after a forced stop, 1 after a natural one). Both phases are one turn; a crash between them discards the turn like any uncommitted turn (§8.4).
* **Zero-Think Turns**: For `MaxThinkTokens = 0` (such as `lightrail-fast`, forced `commit_plan` turns, or guard retries), prefill an already-closed thinking block in the prompt and apply `root ::= ws action` from the first token (`grammar_lazy: false`, omitting `grammar_triggers`). Confirmed on `gpt-oss` and `GLM-4.7-Flash` (4 of 4).
* **Truncation vs. Append-Only KV**: A grammar guarantees valid syntax only if output finishes. If generation hits `n_predict` mid-action, LightRail discards the action and all its disk effects. Every agent-phase `n_predict` is at least `512` tokens, so keeping the broken output would waste context. One rule therefore covers every case:
  * **Rewind the single uncommitted turn** by resending the pre-turn prompt `[]int` plus a short `[Previous action truncated at n_predict; emit a smaller edit.]` notice. The pre-turn prompt already ends with the assistant header, so the notice must not land inside the assistant's message: the arena closes that message, adds the notice, and opens a fresh assistant turn. For ChatML: notice + `<|im_end|>\n<|im_start|>assistant\n`. For Harmony: `<|channel|>commentary<|message|>` + notice + `<|end|><|start|>assistant`. For GLM: `<|user|>` + notice + `<|assistant|>`. All prior Zone 2 turns are kept. Most models simply drop the extra KV entries (`prompt_n` 18 for `Qwen3-Coder` in Question 1). Sliding-window and hybrid models cannot, so for them `--ctx-checkpoints 2` keeps a checkpoint 4 tokens before the end of each prompt (`gpt-oss`: `prompt_n` 25 with checkpoints; without them it re-read the whole 543-token prompt).
  * If `timings.prompt_n` reports a checkpoint miss, or Zone 2 is already `>= 70%` full, compact immediately from Zone 1 KV (§5.1).
  * Two consecutive truncations on the same target return the run to `PLAN` (without counting as a failed hypothesis).

---

## 5. Artificial Context Expansion: Memory Data Structures (`internal/memory`)

### 5.1 The Append-Only Token-ID Prompt Arena (`arena.go`)
KV reuse ends at the first token that differs from the previous prompt. At the `~17 tok/s` prefill measured at shallow context, re-reading 8,000 tokens costs about 8 minutes, and more at depth: the primary's prefill falls to `5.6 tok/s` near 16,000 tokens (§4.2). So between compactions, **every prompt is the previous `[]int` token-ID array plus newly appended token IDs at the end.** Nothing already sent is edited. `prompt_hash = BLAKE3(token_ids)`.

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ ZONE 0: IMMUTABLE KERNEL (~900 tok)                                        │
│ • Coding rules, JSON action envelope, schemas for every phase's tools      │
│ • Token-ID-identical across every run for a given model and LightRail ver. │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 1: FROZEN TASK FRAME (<= 1,800 tok)                                   │
│ • Task spec, acceptance_criteria, verify_cmds, file_refs, policies         │
│ • Scoped project notes supplied by the caller                              │
│ • Import- and directory-proximity AST repo outline biased toward file_refs │
│ • Signatures of the top matching Bank tools and cards                      │
│ • Built once in ORIENT, then token-ID-identical for the whole run          │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 2: APPEND-ONLY LOG (the rest of the context)                          │
│ • Exact model output tokens, observations, phase changes, failure cards    │
│ • Register updates, newly triggered Bank cards, steering messages          │
│ • One-line status on each observation: phase, turns left, verifies left    │
├────────────────────────────────────────────────────────────────────────────┤
│ ZONE 3: GENERATION HEADROOM (2,560 tok reserved)                           │
│ • Phase-capped thinking + grammar-constrained action                       │
└────────────────────────────────────────────────────────────────────────────┘
```

**Registers.** `plan`, `interfaces`, `invariants`, and `graveyard` live in SQLite. An update is appended to the log as a short entry; the latest entry wins. The model writes them through the optional `note` field on any action (§8.1), so recording a fact costs no extra turn. `graveyard` is maintained automatically.

**Compaction.** The log is rewritten only when it would otherwise reach Zone 3, and preferably at a phase boundary once it is 70% full:
1. Restore the KV file saved at the end of Zone 1 (`<run_id>_zone1.bin`). This avoids a cache rewind, which sliding-window models such as `gpt-oss` may only be able to do by re-reading the whole prompt. ORIENT saves the file as soon as it builds Zone 1, with no extra turn: a prefill-only `/completion` request with `n_predict: 1` leaves the slot holding exactly the prompt (Question 2: `n_saved` 2,518 for a 2,518-token prompt; the sampled token is not kept), then `POST /slots/0?action=save`. In Layer 0 restores were exact on both models, `gpt-oss` included without `--swa-full` and across a server restart.
2. Append one fresh block: the current registers, one-line tombstones for older turns, any steering messages still in force, and the last `K=3` turns in full without their thinking.
3. Target 35% of the log's capacity, so compactions are rare. Full original turns and exact token arrays stay in `run_turns`.

   At `16,384` context the log holds `11,124` tokens, so the target is about `3,890` tokens and one compaction costs about 4 minutes of prefill at the shallow rate, or about 5 at the primary's measured rate for that depth (`14–11.7 tok/s` between 3,200 and 5,300 tokens, §4.2).
4. **If the block exceeds the target, shrink it in this fixed order** and stop as soon as it fits:
   1. Replace edit contents and `bank_apply` arguments in the kept turns with the tool, `op` or entry ID, path, and line span. The edits are already on disk, so `code_read` can show them.
   2. Cut each kept observation to its first `400` tokens plus a pointer for re-reading.
   3. Reduce `K` from 3 to 2, then to 1.
   4. Merge the oldest tombstones into a single count line.

   Never dropped: the registers (`plan` 600 tokens, `interfaces` 500, `invariants` 300, `graveyard` 500, enforced when written), the latest failure card (200), the goal of the active focus frame (100), and up to `500` tokens of steering. Steering is kept newest first; older messages that do not fit become one pointer to `code_read(path: "@task/steering")`, which always returns the full text.

   The block therefore always fits. The parts above total at most `2,700` tokens. One kept turn adds at most `912` (a `512`-token action and a `400`-token observation), which leaves about `278` of the `3,890`-token target for the tombstone and pointer lines. Every limit is larger at a larger context.

**Observation cap.** No single observation may append more than `1,500` tokens, whatever the line caps in §6 allow. Longer output is cut at a line boundary and ends with the exact call that continues it.

**Zone 1 overflow.** Title, acceptance criteria, `verify_cmds`, `file_refs`, and policies are always included word for word. The remaining space is filled in order: steering received while queued (up to `500` tokens), description (up to `900` tokens), scoped notes, repo outline, Bank signatures. A shortened description ends with a pointer, and the full text stays readable through `code_read(path: "@task/description")`, `"@task/notes"`, and `"@task/steering"`. These are virtual paths served by the host; they are not files in `/work`. If the always-included fields alone exceed the zone, the run escalates with `task_frame_too_large` before any model turn; submission returns a warning when a byte-count estimate suggests this.

A matching `<model_id>_zone0.bin` gives every new run a prefilled kernel.

**Acceptance test.** In `llama-server` `/completion` responses, top-level `tokens_evaluated` is the *total* prompt token length (`n_prompt_tokens`); the actual uncached newly evaluated count is **`timings.prompt_n`** (and reused prefix count is **`timings.cache_n`**). On every turn that is not a compaction, a focus-frame push or pop, a single-turn truncation rewind, or the turn after a `token_gap` warning, `timings.prompt_n` may exceed `len(new_tokens)` by at most 32. (Correct reuse is always well inside this: the server already holds the reply it generated, so `prompt_n` is `len(new_tokens)` minus the previous output's length, Question 1. A KV file saved after a turn holds the reply but not the arena's closing delimiter, `<|im_end|>\n` or `<|end|>`, so those 1–2 tokens are evaluated after a restore.) Telemetry records `evaluated_tokens = timings.prompt_n` and `cache_miss_tokens = max(0, timings.prompt_n - len(new_tokens))` per turn, and a breach raises a warning event.

### 5.2 Call-Stack Focus Frames (`push_focus` / `pop_focus` in `frames.go`)
Gives a small-context model room for side investigations without filling the main log:
* **`push_focus(goal, max_turns=5)`**: assigns a monotonic `frame_id` within the run (`0` is root), saves slot 0 to a turn-uniqued snapshot `kv_slots/<run_id>_frame_<parent_frame_id>_t<turn_no>.bin` (never overwriting a prior committed parent KV file in place before SQLite commit), restores the Zone 1 KV file, appends a compact snapshot of the current registers (`plan`, `interfaces`, `invariants`) plus the child `goal`, and commits the new `run_frames` row (including `parent_kv_path`) atomically with the turn (§8.4). Frames are read-only. `goal` is at most `100` tokens, and `max_turns` is `1`–`5`.
* **`pop_focus(summary, pin_to_interfaces?)`**: records `popped_at_turn_no` in the turn's commit transaction, restores the parent frame's KV file (`parent_kv_path` from `run_frames`), and appends `[Focus Result: <goal>] -> <summary>` (`<= 150 tokens`), plus any pinned signatures and any register entries written inside the frame, because the parent's log has never seen them. Superseded parent KV snapshots and popped child compactions do not affect root-frame prompt history (`run_compactions` is scoped by `(run_id, frame_id, after_turn_no)`).
* A frame that uses up `max_turns` is popped automatically with its latest notes as the summary.
* **How frame turns are counted**: every turn inside a frame counts against the run's global `max_turns`. It does **not** count against `MaxPlanTurns` (§8); only the `push_focus` turn itself does. Instead, all frames opened during one `PLAN` or `DIAGNOSE` visit share `MaxFrameTurns` (a phase cap, default `10`, §8). When that is used up, open frames are popped automatically and further `push_focus` calls are refused. The forced `commit_plan` turn is therefore only ever taken in the root frame, where `commit_plan` exists.
* Steering with `replan: true` or `interrupt: true` unwinds any active focus frames back to `depth = 0` (`[Focus aborted by steering]`) before returning to `PLAN`.
* KV files are deleted when the run ends.

### 5.3 Episodic Attempt Ledger & AST Cycle Breaker (`ledger.go`)
* On every `VERIFY` transition, LightRail computes `ast_state_hash = BLAKE3(sorted(rel_path + normalized_ast_tokens))` across all modified files and compares it with earlier failed attempts. **When that VERIFY finishes**, it adds one row to `episodic_attempts(run_id, attempt_no, hypothesis, ast_state_hash, manifest_hash, touched_files, touched_symbols, exit_code, tests_passed, tests_failed, error_fingerprint, diagnostic_card)`.
  * **Row contents**: `exit_code` is `0` if everything passed, otherwise the code of the first failing step, with `124` for a timeout and `137` for a killed command. `diagnostic_card` is empty on success. The row is written **in the same transaction that commits the VERIFY turn** (§8.4). A crash at any point before that leaves no row, so the repeated VERIFY reuses the same `attempt_no` and is never compared with itself.
  * **Normalization rule**: `normalized_ast_tokens` strips **only comments and insignificant horizontal whitespace** (preserving Python indentation and every identifier, operator, and literal) so fixing `>=` to `>` or changing a constant never collides as an identical AST hash.
  * **`touched_symbols`**: computed from the diff's changed byte ranges mapped against `tree-sitter` symbol spans (works uniformly for `replace_text`, `replace_symbol`, and `bank_apply`).
* **Hard Anti-Loop Rule**:
  * If `ast_state_hash` equals *any* previously failed `ast_state_hash` in the same run, LightRail flags an **Oscillation Fault**, automatically updates the `graveyard` register, forces transition back to `PLAN`, and forbids re-editing the exact same symbol without either running an `inspect` tool (`run_probe`) or committing a materially different `hypothesis` (normalized text differs from prior failed hypotheses).
  * After `MaxFailedHypotheses` (a phase cap, default `3` distinct failed hypotheses, §8; or `max_verify_attempts`, default `6`), LightRail halts cleanly, restores the **best partial diff** (the syntax-valid `episodic_attempts` `manifest_hash` with the most `tests_passed` / fewest regressions, latest on tie; or baseline if none compiled), and emits an `ESCALATE` receipt with the structured `graveyard` + minimal failing output.

---

## 6. Three-Tier Language-Agnostic Code Intelligence (`internal/codeintel`)

LightRail is never locked to a fixed language list. Every code read, search, edit, and verification request resolves through the highest available tier for each file extension:

### 6.1 Tier 0 — Universal Text & Structural Layer (Every File Type)
* **`code_search(query, kind: text | files, path_glob?)`**: For `kind: text`, wraps `ripgrep --json`, returning ranked matches capped at `150 lines` with exact file/line pointers. For `kind: files`, wraps `ripgrep --files -g <query>`, returning up to `160` repo-relative paths so the model can discover non-AST assets (`testdata/`, migrations, configs) without expanding the 6-tool cap.
* **`code_read(path, lines: [start, end])`**: Capped at `160 lines` per call to prevent context flooding; auto-annotates indentation/brace depth boundaries. When `code_read(path, outline)` is called on a **directory path** (including `"."`), it returns a bounded directory tree listing (`<= 160` entries, respecting workspace ignore exclusions).
* **`edit(op: replace_text, path, old_block, new_block)`**: Requires `old_block` to match **uniquely** once in `path` (with whitespace-normalized fallback diagnostics if indentation drifted).

### 6.2 Tier 1 — Multi-Language `tree-sitter` AST Graph (In-Process)
Uses `go-tree-sitter` compiled grammars (shipping 17 grammars out of the box: Go, Python, Rust, TypeScript, JavaScript, C, C++, Bash, SQL, TOML, YAML, JSON, HTML, CSS, Java, Zig, Ruby). Every CGO `Parser`, `Tree`, `Query`, and `TreeCursor` is explicitly `.Close()`d before returning.
* **Content-Addressed Symbol Cache**: Keyed in SQLite by `BLAKE3(file_bytes)` -> `ast_blobs` & `ast_symbols(blob_hash, symbol_path, kind, signature, doc_head, start_line, end_line, start_byte, end_byte, refs_json)`. Re-indexing unchanged files across runs costs **`0 ms`**.
* **AST Tools Exposed to the Model**:
  * `code_read(path, outline)` -> Compact tree of package/imports/types/functions/methods with signatures and line spans (`~85–92%` fewer tokens than reading the whole file; or directory listing when `path` is a directory).
  * `code_read(path, symbol: <symbol_path>)` -> Exact source + leading doc comment of `Server.handleRun` or `TTLLRUCache.put`.
  * `code_search(query, kind: refs)` -> Combines `tree-sitter` identifier spans across workspace files to distinguish definitions, calls, and imports (no heavy LSP daemon needed).
  * `edit(op: replace_symbol, path, symbol_path, new_source)` & `edit(op: insert_after, path, anchor_symbol, new_source)` -> Byte-exact AST node replacement!
* **`<5 ms` Pre-Write Syntax Gate**: Before *any* non-delete edit (`edit` or `bank_apply`) is kept, `tree-sitter` parses the candidate buffer in memory. If `root.HasError()` introduces *new* `ERROR`/`MISSING` AST nodes compared with the pre-edit AST, the edit is **rejected immediately** with the exact 5-line caret snippet and zero wasted test runs.

### 6.3 Tier 2 — Declarative Toolchain Adapters (`configs/toolchains.toml`)
Zero idle RAM; invokes fast native CLI tools inside the sandbox after syntax check passes and exposes stdlib/dependency documentation lookup:

```toml
[languages.go]
extensions = [".go"]
detect_roots = ["go.mod"]
prepare      = ["go", "mod", "download"]          # network on, before the model starts
lock_files   = ["go.mod", "go.sum"]
lock_sync    = ["go", "list", "-mod=mod", "-deps", "-test", "./..."]   # after a go.mod edit (§9.2)
test_protected = ["**/testdata/**", "**/*.golden"]   # existing files locked by test_edit_policy (§8.2)
test_hooks   = ["func TestMain"]                     # may not be added under add_only (§8.2)
test_results = "go-test-json"                      # enables per-test baseline comparison
format_check = ["gofmt", "-e", "{file}"]
auto_format  = ["gofmt", "-w", "{file}"]
fast_lint    = ["go", "vet", "{pkg_dir}"]
targeted_test = ["go", "test", "-count=1", "-timeout=30s", "-run", "{test_regex}", "{pkg_dir}"]
doc_lookup   = ["go", "doc", "{query}"]

[languages.python]
extensions = [".py", ".pyi"]
detect_roots = ["pyproject.toml", "setup.py", "requirements.txt"]
prepare      = ["lightrail-pyenv", "--wheels-only", "{root}"]   # uv-backed helper: builds venv per lock hash
lock_files   = ["pyproject.toml", "requirements.txt", "uv.lock", "poetry.lock"]
lock_sync    = ["uv", "lock", "--no-build"]          # only when uv.lock exists (§9.2)
test_protected = ["**/conftest.py", "pytest.ini", "tox.ini", "setup.cfg#tool:pytest", "pyproject.toml#tool.pytest", "**/__snapshots__/**"]
test_hooks   = ["**/conftest.py", "pytest_plugins"]
test_results = "pytest-junit"
format_check = ["python3", "-c", "import ast,sys; ast.parse(open(sys.argv[1],'rb').read(), sys.argv[1])", "{file}"]  # py_compile writes __pycache__ and fails on read-only /work
fast_lint    = ["ruff", "check", "--output-format=concise", "{file}"]
targeted_test = ["pytest", "-q", "-x", "--tb=short", "-k", "{test_filter}", "{test_target}"]
doc_lookup   = ["python3", "-m", "pydoc", "{query}"]

# Drop in [languages.rust], [languages.typescript], [languages.c], etc. with zero Go recompilation.
```

* **`lightrail-pyenv` (`/usr/local/bin/lightrail-pyenv`)**: Thin wrapper around pinned `uv` creating isolated virtualenvs in `/var/cache/lightrail/venvs/<lock-hash>`. Under `--wheels-only` (`--only-binary=:all:`, default), `setup.py` / source builds never execute arbitrary `pip` code during `prepare`; `allow_python_sdist = true` in `lightrail.toml` explicitly opts in when needed.
* **Structured `verify_cmds` Parsing (`argv` & Shell Strings)**: `verify_cmds` accepts either argv arrays (`string[][]`, preferred) or command strings (`string[]`). String commands are parsed with a POSIX shell lexer:
  * If a string parses to a single simple command without shell operators (`&&`, `||`, `|`, `;`, redirections, subshells) — optionally preceded by allowlisted `KEY=VAL` environment overrides — LightRail executes the argv directly (applying the `KEY=VAL` pairs in the sandbox environment).
  * When a direct command (argv or simple string) invokes a supported runner (`go test ...`, `pytest ...`), LightRail automatically injects `-json` (`go test`) or `--junitxml=/tmp/lightrail-junit-<idx>.xml` (`pytest`) to parse individual test outcomes cleanly without forcing callers to pass machine-output flags. If a `go test` command sets no `-timeout`, LightRail adds one 10 seconds below the job's `verify_timeout_seconds`, because Go's own default would stop it at 10 minutes.
  * Compound strings using only `&&`, `|`, redirections, or shell expansions execute via `["/bin/bash", "-e", "-o", "pipefail", "-c", cmd]` inside `bwrap` and fall back to exit-code-only reporting (alongside unrecognized runners like `make test`). `pipefail` matters: plain `sh -e` reports success for `go test ./... | tee log` even when tests fail.
  * Strings containing `;`, `||`, a background `&`, or a newline are **rejected at submission** with `verify_cmd_unsafe`, because a later command can hide an earlier failure. Callers submit separate `verify_cmds` instead; each must pass. `allow_baseline_failures: true` is rejected at submission time if *any* `verify_cmd` is not recognized as per-test parseable.
* **`targeted_test` Derivation**: `ready_to_verify(targeted_tests?)` accepts optional test name/regex hints; if omitted, LightRail derives targeted runs from touched Go packages or matching `*_test.go` / `test_*.py` files (skipping the targeted phase if none apply, and always running full `verify_cmds` afterward).
* **`lookup(source: doc, query, lang)` Tool**: Lets the model look up exact `go doc net/http.Server` or `pydoc collections.OrderedDict` / installed dependency signatures in `40 ms` instead of hallucinating API methods.

---

## 7. The Living Capability Bank (`internal/bank`)

The Living Capability Bank serves **both** as **cognitive prosthetics during reasoning/investigation (`inspect`)** and as **high-accuracy token compression during code modification (`transform`, `snippet`, `card`)**.

### 7.1 The Four Unified Bank Modes

| Mode | Allowed Phases | Mutates Files? | Execution Mechanism | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`inspect`** | `PLAN`, `DIAGNOSE` | **No** *(read-only bwrap)* | Executable program/script (Go binary, Python, POSIX sh, or `ast-grep` scan) taking JSON stdin -> structured Markdown/JSON stdout (truncated cleanly at `300 tok`). | Offloads multi-file tracing, interface matrix checks, schema comparisons, micro-fuzzing, and empirical hypothesis probes from neural `<think>` tokens into exact code execution. |
| **`transform`** | `ACT` | **Yes** *(checkpointed)* | Parameterized `ast-grep` YAML rule template OR executable codemod (Go `go/ast`, Python `LibCST`/AST, sh) taking JSON stdin args. | Performs structural or multi-site refactoring in milliseconds from a 20-token tool call with 0% typo rate. |
| **`snippet`** | `ACT` | **Yes** *(target-anchored)* | Verified, lint-clean Go `text/template` code blueprint with typed parameters + `target_path`, `mode` (`create \| insert_after \| replace_symbol`), `anchor_symbol?`. | Expands 50–250 lines of idiomatic, pre-tested architecture (worker pools, caches, HTTP test harnesses) from a 20-token call. |
| **`card`** | *Passive (All)* | **No** | `<= 120`-token Markdown rule/idiom added to the prompt when active files/imports/errors match `triggers`. | Eliminates recurring model pitfalls and enforces repo idioms without requiring the model to search. |

### 7.2 Standard On-Disk Package Format & Sandbox I/O Contract
Every version of a bank entry is an immutable package in `/var/lib/lightrail/bank/packages/<entry_id>/<package_hash>/`, where `package_hash` is the BLAKE3 of its file manifest. Whether a package is verified, staged, or quarantined is recorded **only** in `bank_entries`, never in its path:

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
runner = "binary"                   # "binary" | "python3" | "sh" | "ast-grep" | "template" | "markdown"
file = "go_interface_matrix"
timeout_ms = 5000

[verification]
test_cmd = ["./self_test"]
```

* **Canonical Sandbox I/O Contract**:
  * Workspace is always bind-mounted at `/work` (working directory `/work`, `LIGHTRAIL_WORKSPACE=/work`). The invoked Bank package is mounted read-only at `/bank_entry`; `/tmp` is writable on NVMe. LightRail strips `/work/` from returned paths so all diagnostics are repo-relative.
  * `binary` / `python3` / `sh` runners receive validated JSON args on stdin and write output to stdout. `inspect` output exceeding `300 tokens` is truncated deterministically with `\n[truncated]` (never counted as an `exec_error`).
  * `ast-grep` runners render a parameterized `rule.yaml.tmpl` via Go `text/template` (`Option("missingkey=error")`) using a mandatory `toJSON` template helper (`{{ toJSON .arg }}` — JSON scalar encoding is valid YAML 1.2 scalar syntax, preventing quotes, colons, or newlines in LLM `args` from corrupting YAML structure or injecting rule keys), and execute `ast-grep scan --rule /tmp/rule.yaml` (for `inspect`) or `ast-grep scan --rule /tmp/rule.yaml --update-all` (for `transform`).
  * `snippet` (`runner = "template"`) calls accept `{ target_path, mode: "create" | "insert_after" | "replace_symbol", anchor_symbol?, params: {...} }` inside `bank_apply(id, args)` and pass through the exact same pre-write syntax gate, `file_scope_policy`, and `test_edit_policy` checks as `edit`.
  * **Verification**: `[verification].test_cmd` executes in the `self_test` sandbox profile (`/bank_entry` read-only, `/tmp` + `/scratch` writable, no host workspace, network off, `768 MiB`, `30 s`). `card` entries verify `<= 120` tokens and valid `error_regex`; `template` entries verify Go template syntax plus syntax-valid rendering on sample fixture args.

### 7.3 Retrieval, Telemetry & Self-Cleaning Lifecycle
1. **Zero-RAM Hybrid Ranking**:
   * SQLite FTS5 (`bm25(bank_fts, 0.0, 0.0, 5.0, 2.0, 3.0)`; the first two `0.0` weights belong to unindexed `id` and `state`) indexes `(title, summary, keywords_and_imports)` filtered by active workspace languages (checked via `languages_json`). Raw user/LLM queries in `lookup(source: bank, query)` are tokenized and double-quoted before `MATCH` so punctuation (`net/http.Server`, `foo-bar`, `NOT`) cannot trigger FTS5 syntax errors.
   * Final rank: $\text{BM25} \times (0.5 + \frac{\text{invocations} - \text{exec\_errors} + 1}{\text{invocations} + 2})$, sorted ascending because FTS5 returns more negative scores for better matches. The smoothed success rate is defined at zero uses: a new tool starts at a neutral `0.5`, rises with each success, and falls with each error.
   * The top 5 callable entries have their 1-line signatures frozen into Zone 1 at ORIENT. Cards triggered later are appended to the log once each. `lookup(source: bank, query)` finds more on demand.
2. **Manual / Cloud Curation & Live Update Safety**:
   * `bank_entries` is keyed by `(id, state)`, so a staged update can exist alongside the verified version.
   * Pushing via `lr bank push ./dir` or MCP `bank_upsert` validates `[verification]` in `self_test` and stores passing updates in state `staging`. Explicit promotion (`lr bank push --promote`, `bank_promote`, or dashboard) replaces the verified row with the staged one in one SQLite transaction. Quarantining works the same way: the transaction first deletes any older quarantined row for that `id`, then changes the state, so the `(id, state)` constraint always holds. No files move, so a crash cannot leave the disk and database disagreeing.
   * **Runs are pinned.** ORIENT records every verified `entry_id -> package_hash` in `runs.bank_snapshot_json`, and all Bank calls in that run, including crash replays, resolve through it. A promotion therefore never changes a tool whose signature is already frozen in Zone 1. Quarantine is the exception: it applies at once, and the call returns `tool_quarantined`.
   * Packages are deleted only when no `bank_entries` row and no unfinished run's snapshot references them.
3. **Local Post-Run Harvester (`harvester.go`)**:
   * During `PLAN`/`DIAGNOSE`, the model has a `/scratch` directory inside its sandbox where it may run short one-off Python/Go/shell diagnostic probes (`run_probe`).
   * When a run succeeds (`verify_passed = 1`), `harvester.go` records any scratch probe that preceded the winning hypothesis as a `staging` entry (visible via `GET /v1/bank/staging` and MCP `bank_list_staging`) for human/cloud curation and promotion.
4. **Telemetry & Fault Quarantine (`scoring.go`)**:
   * Tracks `invocations`, `exec_errors`, `runs_used`, `runs_passed`, `lines_survived`, and `tokens_saved_est`.
   * An entry is quarantined automatically only for **faults of its own**: its self-test fails, or at least 30% of 10 or more invocations end in an execution error, a timeout, or output rejected by the syntax/scope gate.
   * Run pass rate is reported but never triggers quarantine. A small model fails many runs for unrelated reasons, so a pass-rate cutoff would remove good tools that happen to be used on hard tasks.
5. **Measuring Whether the Bank Helps**:
   * `lr eval compare --bank on,off` runs the same eval tasks with the Bank enabled and hidden, using the same model and seeds. It reports the difference in solved tasks, active time, and tokens.
   * Compare the **whole Bank**, not each entry. Ten tasks, two arms, and three seeds is 60 runs, or several days on this host. Per-entry comparisons would take months.
   * Run it once when the Tier A core seed Bank is complete and again after Tier B expansion, at `background` priority.

### 7.4 Phased Day-1 Seed Bank (`seed_bank/`)
Ship in two steps so Layer 5 reaches `lr eval compare --bank on,off` quickly without building complex static analyzers upfront:

* **Tier A — Layer 5 Core Seed (6 entries, built first & benchmarked)**:
  1. `call_graph_slice` (`inspect`, universal `tree-sitter` N-hop caller/callee impact slice)
  2. `go_wrap_bare_err_returns` (`transform`, parameterized `ast-grep` error-context wrapper)
  3. `go_scaffold_table_test` (`transform`, Go AST table-driven `*_test.go` generator)
  4. `py_scaffold_pytest_parametrize` (`transform`, Python AST `pytest.mark.parametrize` generator)
  5. `go_concurrency_and_sql_pitfalls` (`card`, triggered by `sync`, `errgroup`, `database/sql`, or `-race`)
  6. `py_mutable_defaults_and_clock_pitfalls` (`card`, triggered by `time`, `asyncio`, `dataclasses`)

* **Tier B — Post-Validation Expansion (10 entries, added after Tier A proves positive delta)**:
  7. `go_interface_matrix` (`inspect`, compiled Go binary using `go/packages` + `go/types`)
  8. `go_error_flow_trace` (`inspect`, compiled Go binary tracing unwrapped/swallowed errors)
  9. `py_exception_and_none_flow` (`inspect`, Python AST nullable/uncaught-exception trace)
  10. `schema_struct_diff` (`inspect`, SQL/JSON/OpenAPI vs Go structs or Python dataclasses/Pydantic)
  11. `hypothesis_micro_probe` (`inspect`, bounded edge-case table runner for pure Go/Python functions)
  12. `go_thread_context_param` (`transform`, compiled Go AST/types tool threading `ctx context.Context`)
  13. `go_bounded_worker_pool` (`snippet`, `context.Context`-aware bounded worker pool)
  14. `go_httptest_json_harness` (`snippet`, `httptest.NewServer` + JSON assertion helper)
  15. `py_sqlite_wal_repo` (`snippet`, thread-safe `sqlite3` WAL connection context manager)
  16. `py_ttl_lru_cache` (`snippet`, `OrderedDict` + injectable monotonic clock TTL/LRU cache)

---

## 8. The Bounded Execution State Machine (`internal/engine`)

Canonical phase values are `ORIENT | PLAN | ACT | VERIFY | DECIDE | DIAGNOSE | REVIEW` (`DIAGNOSE` shares `PLAN`'s 6-tool read-only grammar and `MaxPlanTurns = 8` budget, using `MaxThinkTokens = 900` and post-failure diagnostic prompt framing). Each LLM phase exposes **at most 6 tools**, enforced by that phase's grammar. All schemas sit in Zone 0, so changing phase never changes the prompt prefix. Per-phase turn caps (`MaxPlanTurns = 8` for `PLAN` and `DIAGNOSE`, `MaxActTurns = 10` per cycle) keep a stuck model from burning all 40 turns in one phase: 1 turn before the cap LightRail injects a warning asking to commit/verify. If `commit_plan` has not been called by the turn before the cap, **the last turn of `MaxPlanTurns` (turn 8 by default) is a `MaxThinkTokens = 0` turn whose grammar allows only `commit_plan`** (enforcing §5.3's materially-different-hypothesis check after an Oscillation Fault, and escalating `stuck_in_phase` if that fails). Hitting `MaxActTurns` in `ACT` forces `VERIFY` (if edits exist) or returns to `PLAN`.

**Phase caps are configurable (user decision, LTRL-257).** The numbers in this section and in §4.4, §5.2 and §5.3 are defaults. Each can be set at two levels, and the more specific one wins:

| Cap | Default | Applies to |
| :--- | ---: | :--- |
| `MaxPlanTurns` | `8` | each `PLAN` or `DIAGNOSE` visit |
| `MaxActTurns` | `10` | each `ACT` cycle |
| `MaxFrameTurns` | `10` | all focus frames of one `PLAN` or `DIAGNOSE` visit (§5.2) |
| `MaxFailedHypotheses` | `3` | the run (§5.3) |
| `MaxThinkTokens`, `MaxActionTokens` | per phase (§4.4) | each turn of that phase |

1. **The model profile** holds its defaults in `model_profiles.phase_caps_json`, written by `lr model onboard` or `lr model tune` (a slower or thinking model may need different ones). A cap the profile leaves out takes the default above.
2. **The task** may override any of them in `budget.phase_caps` (§11.1).

The effective caps are fixed when the run starts and stored in `runs.phase_caps_json`, so recovery and the receipt use the same values. Submission refuses a task with `invalid_budget` if a cap is below `1` (or below `0` for `MaxThinkTokens`), or if any phase's `MaxThinkTokens + MaxActionTokens + 32` (the forced sequence) would exceed Zone 3's `2,560` tokens with the active profile's values. The warning turn, the forced `commit_plan` turn and the `ACT` cut-off always follow the effective caps. Every turn still counts against `max_turns`, which bounds the run whatever the phase caps are.

Only turns in which the model generates an action count toward these caps and `max_turns`. ORIENT and VERIFY run no model. Each VERIFY still gets its own `run_turns` row so that it can be committed and recovered like any other turn (§8.4).

```text
  [TaskPacket]
       │
       ▼
 ┌───────────┐  No LLM. Stage workspace, prepare dependencies (§9.2), index AST,
 │ 1. ORIENT │  save baseline_manifest_hash right after staging, run baseline verify_cmds,
 └─────┬─────┘  restore the baseline manifest, build Zones 0-1
       ▼
 ┌───────────┐  Think 1000 (DIAGNOSE: 900) | read-only sandbox | <= 8 turns | 6 tools
 │ 2. PLAN / │◄────────────────────────────────────────────────────────┐
 │  DIAGNOSE │  ends with commit_plan (turn 8 forces commit_plan-only) │
 └─────┬─────┘                                                         │
       ▼                                                               │
 ┌───────────┐  Think 250 | checkpoint taken | <= 10 turns | 6 tools   │
 │ 3. ACT    │◄───────────────────────────┐                            │
 └─────┬─────┘  ends with ready_to_verify │                            │
       ▼                                  │                            │
 ┌───────────┐  No LLM. Format/lint ->    │                            │
 │ 4. VERIFY │  targeted test ->          │                            │
 └─────┬─────┘  verify_cmds               │                            │
       ▼                                  │                            │
 ┌───────────┐  failed, first miss on ────┘                            │
 │ 5. DECIDE │  this plan                                              │
 │           │  2 misses on one hypothesis, or oscillation ────────────┘ (enters DIAGNOSE)
 └─────┬─────┘  3 failed hypotheses, or a budget cap ──► ESCALATE (restore best partial diff)
       ▼ passed
 ┌───────────┐  Think 250 | one turn. Map each acceptance criterion to evidence
 │ 6. REVIEW │  first unmet criterion returns to PLAN once (if budget remains);
 └─────┬─────┘  unmet again or out of budget ──► ESCALATE (criteria_unmet)
       ▼ all criteria met / unverified only
     DONE receipt
```

### 8.1 Phase Tool Sets

| Tool | Replaces | PLAN / DIAGNOSE | Focus frame | ACT |
| :--- | :--- | :---: | :---: | :---: |
| `code_read(path, outline \| symbol \| lines)` | `code_outline`, `code_read_symbol`, `read_span`, `list_dir` | ✓ | ✓ | ✓ |
| `code_search(query, kind: text \| refs \| files, path_glob?)` | `search_text`, `code_find_refs`, `find_files` | ✓ | ✓ | ✓ |
| `lookup(source: doc \| bank, query, lang?)` | `code_doc`, `bank_search` | ✓ | ✓ | |
| `run_probe(inspect_id + args \| scratch code)` | `run_inspect_tool`, `run_scratch_probe` | ✓ | ✓ | |
| `push_focus(goal, max_turns?)` | | ✓ | ✓ *(depth < 3)* | |
| `pop_focus(summary, pin_to_interfaces?)` | | | ✓ | |
| `commit_plan(hypothesis, target_files, planned_edits)` | | ✓ | | |
| `edit(op, path, ...)` | `edit_replace`, `code_replace_symbol`, `code_insert_after`, `create_file`, `delete_file` | | | ✓ |
| `bank_apply(id, args)` | `run_transform_tool`, `expand_snippet` | | | ✓ |
| `rollback_attempt()` | *(restores checkpoint from start of current `ACT` cycle)* | | | ✓ |
| `ready_to_verify(targeted_tests?)` | | | | ✓ |
| **Total** | | **6** | **6** | **6** |

* `edit.op` is one of `replace_text`, `replace_symbol`, `insert_after`, `create`, `delete`. The grammar gives each `op` its own argument shape.
* ACT includes reading and searching because the model must see current text to match `old_block`, and must be able to re-read its own edits.
* The action envelope is `{"tool": ..., "args": {...}, "note"?: {"slot": "plan|interfaces|invariants", "text": ...}}`. `note` replaces `mem_write`.
* Argument shapes, keys in this order (`internal/llama/grammar.go`; `?` marks an optional key):
  * `code_read`: `{path, outline: true}`, `{path, symbol}` or `{path, lines: [start, end]}` (1-based).
  * `code_search`: `{query, kind, path_glob?}`. `lookup`: `{source, query, lang?}`.
  * `run_probe`: `{inspect_id, args: {...}}` or `{code, lang?}` for scratch code.
  * `push_focus`: `{goal, max_turns?}` with `max_turns` `1`–`5`. `pop_focus`: `{summary, pin_to_interfaces?: [signature, ...]}`.
  * `commit_plan`: `{hypothesis, target_files: [path, ...], planned_edits: [text, ...]}`, each list non-empty.
  * `edit`: `{op: "replace_text", path, old_block, new_block}`, `{op: "replace_symbol", path, symbol_path, new_source}`, `{op: "insert_after", path, anchor_symbol, new_source}`, `{op: "create", path, content}` or `{op: "delete", path}`.
  * `bank_apply`: `{id, args: {...}}`. `rollback_attempt`: `{}`. `ready_to_verify`: `{targeted_tests?: [name or regex, ...]}`.
  * The forced `commit_plan` turn's grammar allows only `commit_plan`. A focus frame at depth `3`, or after `MaxFrameTurns` is used up, has no `push_focus`.
  * Length limits other than REVIEW's `evidence` (such as `goal`'s `100` tokens) are checked by the engine, not the grammar; `n_predict` bounds the whole action.
* REVIEW has no tools. `acceptance_criteria` is a list of at most 12 strings, one criterion each; a longer list or a single string is rejected at submission with `invalid_criteria`, and LightRail never splits text itself. The REVIEW grammar accepts exactly one entry per criterion, in order: `[{id, status: "met" | "unmet" | "unverified", evidence}]`, where `id` is the criterion's 1-based position and `evidence` is at most 120 characters, so 12 entries fit in REVIEW's `768` action tokens. LightRail adds the criterion text to the receipt. If the list is empty or missing, REVIEW gets one criterion: "The change does what the description asks." An `unmet` entry triggers one return to `PLAN` if budget remains (else `escalated: criteria_unmet`). A second `REVIEW` pass with any `unmet` criterion always escalates; `unverified` is allowed when `verify_cmds` pass and is flagged in `criteria_json`.

### 8.2 What "Done" Means
Exit code 0 is necessary but not sufficient.

1. **Baseline.** ORIENT runs every verify command against the freshly staged tree, then restores that tree (§2.3). It records each command's exit code and, where the toolchain adapter can parse them (§6.3), individual test results.
2. **Verify rule.** All of these must hold:
   * Every `verify_cmd` exits 0. With `allow_baseline_failures: true`, remaining failures must instead be a subset of the baseline failures by test ID. If any submitted `verify_cmd` cannot be parsed per test, `allow_baseline_failures: true` is rejected at submission time.
   * **Every test that passed on baseline still runs and passes.** A test that is now missing or skipped counts as failed, and the failure card names it (`missing: TestEvict (passed on baseline)`). Without this rule, one new file can turn a failing suite into exit code 0: a Go `TestMain` that calls `os.Exit(0)`, or a `conftest.py` that skips everything.
   * **At least one test passes** for each per-test command that ran any tests on baseline. Otherwise the attempt fails with `no_tests_ran`.
   * Tests are compared by top-level Go test (package and function) and by pytest function without its parameter list, because subtest names and parameter IDs may be generated. Subtests that disappear are listed in the receipt.
   * Under `test_edit_policy: allow`, a baseline test whose definition the diff removes or renames is exempt, and the receipt lists it in `removed_tests`.
   * Commands that only report an exit code, such as `make test`, cannot be checked this way. The receipt marks them `exit_code_only`.
3. **Non-empty diff.** An empty diff never yields `done`. It yields `escalated` with reason `no_change_needed`, plus the model's explanation.
4. **Test protection (`test_edit_policy`: `add_only | allow | forbid`, default `add_only`).**
   * Checked pre-write on `edit`/`bank_apply` and re-verified on rescan against baseline ASTs:
     * `add_only` permits creating new test files, adding imports to existing test files, adding new top-level test functions, and **adding cases inside an existing test** under one exact rule: every existing statement and table element must still be present, unchanged and in the same order. The only allowed additions are new elements in a test-table literal (Go slice/map literal, `@pytest.mark.parametrize` list) or new `t.Run(...)` statements with new names. It forbids any other change to, or deletion of, existing test functions, fixtures, test helper functions, or test config files (`conftest.py`, `*_test.go` shared helpers), and rejects duplicate test symbol names in the same scope (e.g., shadowing an existing Python `def test_foo`). It also forbids changing or deleting anything in the adapter's `test_protected` list (golden files, `testdata/`, pytest settings; `file#table` protects one table of a file), and adding anything in `test_hooks` (a Go `TestMain`, a new `conftest.py`). New files under `testdata/` are allowed. A job that must change these uses `allow`. For Tier-0 languages without tree-sitter grammars, `add_only` permits creating new test files only.
     * `forbid` rejects any change to test files, test configs, or `test_protected` files.
     * These checks stop the known ways to disable tests. The baseline rule in item 2 catches the rest, because it looks at which tests actually ran.
5. **Evidence strength.** The receipt's `verification` field is one of:
   * `fail_to_pass`: either of these now passes:
     * an **existing** test, unchanged by the run, that failed on baseline for any reason, including not compiling. The caller wrote it, so a compile failure still counts.
     * an **added** (or modified) test that **ran and failed** on the baseline code. When baseline had 0 failures and the diff added new tests, LightRail stages only the test-file diff onto a temporary copy of baseline and runs `verify_cmds` once to find out.
   * `new_symbol_only`: the added tests fail on baseline only because something does not exist yet: a Go build failure, or a Python collection error, `ImportError`, `AttributeError`, or `NameError`. This shows the symbol is new, not that it behaves correctly; a test with no assertions gets the same result.
   * `regression_only`: all `verify_cmds` pass, including any newly added tests when staged against baseline, so nothing proves new behavior wasn't already present. If no command could be parsed per test, this is the strongest label available.
   * `no_regression`: passed under `allow_baseline_failures`.
   * `none`: no `verify_cmds` were supplied, or they ran no tests before or after the change; only syntax, lint, and exit codes were checked.

   If any allowed baseline failure remains, the label is always `no_regression`. Otherwise the receipt reports the strongest label that applies, in the order listed. It also lists the supporting test IDs and marks each as `existing` (present in the baseline and unchanged by the run) or `added` (written or modified during the run).
6. **Criteria report.** REVIEW lists every acceptance criterion as `met`, `unmet`, or `unverified`, with file and line or test name. This is the model's own claim and is labelled that way. It never raises the `verification` label.

LightRail reports this evidence and stops there; what to accept is the caller's decision. The strongest result is `fail_to_pass` supported by at least one **`existing`** test, because the caller wrote that test and the run could not change it. It proves what that test checks and nothing more.

`fail_to_pass` supported only by `added` tests is weaker: the model wrote both the code and the test, and a wrong test can agree with wrong code. Treat it, like every other label, as needing review. A caller that wants to accept results without review should supply a failing test up front. Jobs that only add new APIs will otherwise usually report `new_symbol_only`.

`escalated` means LightRail stopped without a verified result. It describes the outcome only: LightRail notifies no one and takes no further action. Before a run ends this way, it may get one retry on the secondary model (§8.6); `escalated` is reported only after that retry, if any, has also failed.

### 8.3 Queueing and Steering
There is one model slot, so exactly one run is active. Every other request takes one of two paths:

* **Queue.** New runs and chat requests wait in a persistent queue ordered by `priority` (`interactive` > `normal` > `background`), then by arrival. By default the active run is not preempted: streaming chat clients receive keep-alives while queued, and non-streaming chat requests receive `429` with `Retry-After` when the expected wait exceeds `chat_max_wait` (default `60s`, meaning non-streaming chat returns `429` whenever an autonomous coding run is active). `preempt_background_for_chat = true` pauses a `background` run between turns (saving slot 0 to NVMe and setting its status to `paused`) to serve `interactive` chat. The `paused` run resumes as soon as the chat run ends, ahead of the queue. Layer 0 found this cheap enough to turn on: pause plus resume took under 1 s at 8k tokens and about 1.5 s at 16k for the primary (under 0.4 s for `gpt-oss`), and a full-context save (`1,160 MiB` for the primary, written in 0.7 s) lowered `MemAvailable` by at most `45 MiB`, with dirty pages peaking at `193 MiB` (Questions 2 and 4). The chat itself starts with a cold cache. The default stays `false` until the user changes it in the host configuration (§12.4).
* **Pause.** Queue pauses are stored in `service_state` with a reason (`manual`, `llama_crash`, `maintenance`), so a daemon restart does not silently resume the queue. The queue runs only when no reason is set. `lr queue resume --reason=<r>` clears one reason; without `--reason` it clears all. `maintenance` is also cleared at daemon startup, so an upgrade that reboots the host cannot leave the queue paused.
* **Steer & Amend.** `POST /v1/runs/{id}/messages` adds guidance to an active run, or amends a `queued` run.
  * On a **`queued`** run: validated `amend` updates `runs.spec_json` immediately (`applied_turn_no = 0`), text notes go into Zone 1 (§5.1), and `steered` is emitted (`replan`/`interrupt` are ignored).
  * On a **`running`** run: appended to the log at the next turn boundary as a user instruction, tokenized with `SafeTokenizer` (§4.1 item 4), keeping the KV cache.

```json
{ "text": "Reuse the existing metrics package instead of adding counters.",
  "replan": false, "interrupt": false,
  "amend": { "file_refs_add": ["internal/metrics/**"] } }
```

* `replan: true` unwinds any focus frames and returns the run to PLAN. This does not count as a failed hypothesis.
* `interrupt: true` stops the current generation or sandbox command immediately and discards the incomplete action.
* `text` is optional when `amend` is present, and is at most `2,000` bytes. A longer message is rejected with `message_too_long`.
* Free text cannot widen file scope or change `verify_cmds`; those need an explicit `amend`. Its accepted keys are `file_refs_add` (adds patterns) and `verify_cmds` (replaces the whole list). The new commands pass the same checks as at submission (§6.3), and an invalid `amend` is rejected at once without changing the run.
* **Amended `verify_cmds` get their own baseline.** On a running run, LightRail runs each command that is not already in `baseline_json` against a temporary copy of the baseline tree and stores the result before the next VERIFY. Otherwise the rules in §8.2 would have nothing to compare with.
* **Steering that arrives late is acted on, not just re-tested.** If text arrives during VERIFY, DECIDE, or REVIEW and the run would otherwise finish, the run returns to `PLAN` with the message in its log. This does not count as a failed hypothesis, and DONE then needs a new VERIFY and REVIEW. An `amend` of `verify_cmds` without text only repeats VERIFY and REVIEW.
* **Late steering never costs a verified result.** If too little budget remains for another cycle, or the new work fails to verify before a limit is reached, the run finishes as `done` with the result it had already verified. The receipt then lists the message in `steering` as `applied: false`. This fallback is not available after an `amend` of `verify_cmds`, because the earlier result was never checked against the new commands.
* Every steering message is stored, survives compaction and restarts, and appears in the receipt.

### 8.4 Crash Recovery
Runs last for hours on a machine that runs 24/7, so a restart must not lose them. The unit of recovery is the **turn**.

**Commit order for each turn:**
1. Insert a `run_turns` row with the parsed action, `frame_id`, and state `started`.
2. Execute the action.
3. Write any new file contents to the CAS and `fsync` both the files and their directories, then store the workspace manifest. This must finish before step 4, so a committed turn never points to missing content.
4. In one transaction: mark the turn `committed`, store its observation, `rendered_tokens_blob`, `prompt_hash`, and `manifest_hash`, insert the matching `run_manifests` row, commit any `run_frames` push/pop row updates, insert the `episodic_attempts` row if this was a VERIFY, set `applied_turn_no` on steering messages this turn consumed, and update Bank counters, registers, phase, and run counters.

A compaction happens between turns. Its `run_compactions` row is committed in its own transaction before the first prompt that uses it is sent.

**On startup**, before accepting work, `lightraild` kills leftover sandbox cgroups. It marks every unfinished `chat` run, `running` or `queued`, as `failed` with reason `client_gone`, because its client is gone. It then takes the remaining `running` run through these steps, followed by any `paused` run:
1. **Increment and commit `recovery_count` FIRST** (before touching workspace files or re-executing any action). If `recovery_count > 3` without a newly committed turn since the prior recovery, immediately mark the run `failed` with reason `crash_loop`, commit, and resume the queue — preventing infinite crash loops on deterministic panics.
2. Restore the workspace to the last committed manifest (from the latest committed `run_turns.manifest_hash`, or `runs.baseline_manifest_hash` if no turn has committed yet). If `phase` is still `ORIENT`, discard the workspace and re-run ORIENT from scratch instead.
3. Re-execute a `started` but uncommitted action from that clean state (safe because sandboxed actions have no effects outside `/work`, `/scratch`, and the dependency caches, where repeating a download is harmless, and `push_focus` writes to turn-uniqued KV paths without clobbering committed parent snapshots). An incomplete generation is simply generated again.
4. Rebuild the active frame's `[]int` token array from `runs`, `run_frames` (identifying `active_frame_id`), `run_compactions` (**filtered by `frame_id = active_frame_id`**), and `run_turns.rendered_tokens_blob` (**filtered by `frame_id = active_frame_id` after the active frame's latest compaction**), and verify its `prompt_hash`. Restore the newest `kv_files` entry whose `(model_id, llama_commit, ctx_size, kv_type_k, kv_type_v, flash_attn, swa_full, prefix_hash)` all match; otherwise prefill from scratch.
5. Emit a `recovered` event and resume the state machine (`recovery_count` resets to `0` once a new turn commits).

**Other cases:**
* **`llama-server` dies alone**: the supervisor restarts it with backoff and retries the turn. Three crashes in 10 minutes pause the queue (reason `llama_crash`) and raise a visible alert.
* **Restart during VERIFY**: VERIFY runs again from the start.
* **Budgets** count active time only. Downtime and queue time are excluded.
* **Database**: `synchronous=FULL`, because WAL with `NORMAL` can lose the latest commits on power loss. The write rate is low enough that the cost is negligible.

**Acceptance test.** `kill -9` the daemon, `llama-server`, and a sandboxed test at random points during an eval run — plus a deterministic panic test on an uncommitted action and a crash mid-`push_focus`. Each recoverable run must finish with a workspace matching its manifest and zero duplicated turns; the panic test must halt cleanly as `crash_loop`.

### 8.5 Zero-Turn Output Compression (`internal/verify/compress.go`)
Raw compiler and test outputs regularly exceed 3,000 tokens of noise. `compress.go` deterministically distills `VERIFY` output to **`<= 200 tokens`**:
* Strips passing `[ PASS ]` lines, progress bars, download logs, and duplicate Go/Python traceback frames inside stdlib/site-packages.
* Extracts: `(1) failing command & exit code`, `(2) up to 3 primary compiler/assertion failure locations`, `(3) local variable diff if pytest/go-cmp`, and `(4) auto-extracted 7-line source window around the first error line`.
* Reports sandbox limits plainly, for example `killed: exceeded 768 MiB` or `timed out after 300 s` (the job's own limit, §9.1), so the model does not treat them as logic errors.

---

### 8.6 Escalation Retry on the Secondary Model
One model profile is the **primary** (`is_active`) and at most one is the **secondary** (`is_secondary`, set by `lr model activate --secondary`). The primary runs every request. The secondary is used only for this retry. Only one model fits in RAM, so the two are never loaded together.

**When a run is retried.** A `task` run on the primary that would end `escalated` with one of these reasons gets **one** retry on the secondary: `hypotheses_exhausted`, `verify_attempts_exhausted`, `stuck_in_phase`, `turns_exhausted`, `criteria_unmet`. These are the reasons where another model might succeed. There is no retry for `dependencies_unavailable`, `task_frame_too_large`, `no_change_needed` or `time_exhausted`, nor for `failed`, `canceled`, `chat` or `eval` runs, nor when no secondary is set or `escalation_retry = false` (§12.4).

**How the retry runs.**
1. The run stays `running`; no interim `escalated` status is stored or reported. LightRail records the primary attempt (reason, best partial manifest, graveyard, counters) in `runs.attempts_json`, emits a `model_switch` event, and sets `runs.attempt = 2`.
2. The workspace is restored to the primary attempt's **best partial diff** (§5.3), or the baseline if none compiled. Baseline results are kept; ORIENT does not run again.
3. `llama-server` is restarted with the secondary profile. Its tokenizer differs, so no token array, KV slot or Zone 0 snapshot carries over: the prompt is rebuilt from the task frame (Zone 1), any steering, and a handoff note listing the primary's failed hypotheses and the minimal failing output. The note is untrusted text, tokenized with `SafeTokenizer` (§4.1 item 4).
4. The secondary starts at `PLAN` with fresh `max_turns`, `max_verify_attempts` and `MaxFailedHypotheses` budgets. Its phase caps (§8) are recomputed from the **secondary's** profile defaults, with the task's `budget.phase_caps` overrides applied on top, and stored in `runs.phase_caps_json`. Submission validates the overrides against both profiles. `max_wall_seconds` is not reset: it covers both attempts, so the caller's time limit holds.
5. After the run ends, the primary is loaded again before the next queued run starts.

**Result.** If the secondary reaches `done`, the run is `done` and `runs.model_id` names the secondary. If it also escalates, the run is `escalated` with the secondary's reason, and the patch is the better of the two best partial diffs, ranked as in §5.3. The receipt's `attempts` array lists each attempt's `model_id`, outcome, `escalation_reason`, `turns_used`, `verify_attempts` and effective `phase_caps`, so the caller can see that a retry happened.

**Crash recovery.** `runs.attempt` is committed before the model switch, so recovery (§8.4) resumes on the right model.

## 9. Sandbox & Hardware Watchdogs (`internal/sandbox`, `internal/llama`)

### 9.1 What the Sandbox Is For
This is a private, single-user machine, so the sandbox is not a defence against hostile users. It exists because code written by a small model runs unattended around the clock, and it contains three kinds of accident:
1. **Memory**: a runaway test must not push a 13 GiB model out of RAM.
2. **Damage**: a bad script must not alter the host, the Bank, the database, or another run's files.
3. **Reproducibility**: no network and a known file tree, so a passing result means the same thing tomorrow.

Keep it small: one `bubblewrap` wrapper with six profiles. No seccomp policy, containers, or images. Every profile mounts `/tmp` from an NVMe per-command directory under `/var/lib/lightrail/runs/<run_id>/tmp/` (never `tmpfs`, so compiler/test temp files never count against `memory.max`).

| Profile | Used by | `/work` | `/scratch` | `/bank_entry` | `GOCACHE` | Network | Memory | Timeout |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ro` | `run_probe`, linters, doc lookup | `ro` | `rw` | `ro` *(if inspect)* | `overlay` *(Go only)* | off | 768 MiB | 60 s |
| `rw` | `bank_apply`, formatters, VERIFY | `rw` | none | `ro` *(if bank)* | `rw` *(Go steps only)* | off | 768 MiB | 300 s; VERIFY uses `verify_timeout_seconds` |
| `prepare` | dependency download in ORIENT | `ro` | none | none | `rw` *(Go only)* | **on**, host blocked | 768 MiB | 600 s |
| `prepare_sync` | lock file update after a dependency edit (§9.2) | `overlay` | none | none | `rw` *(Go only)* | **on**, host blocked | 768 MiB | 600 s |
| `prepare_inline` | `go mod tidy` for `inline` workspaces only, before the baseline manifest | `rw` | none | none | `rw` *(Go only)* | **on**, host blocked | 768 MiB | 600 s |
| `self_test` | `bank_upsert` verification | none | `rw` | `ro` | none | off | 768 MiB | 30 s |

**`overlay` mounts.** The command sees the real directory but writes to a throwaway layer in its own NVMe temp directory (`bwrap --overlay`; Debian 13 ships bubblewrap `0.12`). Nothing it writes reaches the original.
* `GOCACHE` must be an overlay, not a read-only mount. With a read-only cache, Go cannot index a standard package it has not seen before and reports `package net/http is not in std`. `go vet` then fails on correct code, and `go doc` cannot find real packages. This was reproduced with Go 1.27.4.
* Upper layers are never `tmpfs`, so they do not count against `memory.max`. They are deleted when the command ends.
* The daemon tests an overlay mount at startup and refuses to start if it fails.

**VERIFY time limit.** `budget.verify_timeout_seconds` (default `300`, at most `1,800`) applies to each `verify_cmd` separately, including in the baseline and evidence runs. A larger value is rejected with `invalid_budget`. If a command times out on baseline, the run raises a `warning` event, because it will probably time out again.

**`prepare` network isolation.** The three `prepare` profiles must never share the host's network namespace, because LightRail's API needs no login and treats `127.0.0.1` as trusted. They run in their own namespace like every other profile, with outbound access through `slirp4netns --disable-host-loopback`. That blocks the API on `8420` and `llama-server` on `8081` through loopback. The host's own Tailscale address is still reachable that way, so `guard.go` also refuses it (§11).

`GOMODCACHE` and the virtualenv cache are writable only in the `prepare` profiles. Checks that run in `ro` (`format_check`, `fast_lint`, doc lookup) must not need to write to `/work`.

`lightraild` runs as the unprivileged `lightrail` user, never as `admin`, which has passwordless sudo on this host.

### 9.2 Dependencies
Runs are offline, so dependencies are fetched before the model starts:
* ORIENT runs the adapter's `prepare` commands (for example `go mod download`, or `lightrail-pyenv` building a virtualenv from wheels only) in the `prepare` profile, with exponential-backoff retry on transient Wi-Fi errors. Results are cached by the hash of the lock files.
* The Go module cache and virtualenvs are read-only during the run. `GOCACHE` persists per repository and is mounted `rw` **only** for Go toolchain verification/compilation steps. `run_probe`, linters, and doc lookup get it as an overlay (§9.1), so they can use it but never change it. Non-Go `bank_apply` does not get it at all.
* **Changing dependencies.** The model adds a dependency by editing `go.mod` (or the Python equivalent) with an explicit version. It cannot write the matching `go.sum` hashes itself, and `go mod download` alone does not add the ones the build needs. So if an in-scope edit changes a dependency file, then before VERIFY:
  1. LightRail runs the adapter's `lock_sync` command in `prepare_sync`, where `/work` is an overlay.
  2. The host copies back only the files listed in `lock_files`, and only if they are regular files. Everything else in the overlay is discarded.
  3. `prepare` runs again to fill the module cache or virtualenv. The updated lock files are part of the patch, and the receipt lists them.
* For Go, `lock_sync` is `go list -mod=mod -deps -test ./...`. It adds the missing `go.mod` and `go.sum` entries without the unrelated cleanup that `go mod tidy` would put in the patch.
* For Python, `lock_sync` runs only when `uv.lock` exists. A plain `requirements.txt` needs no lock step. `poetry.lock` is not supported: changing it escalates.
* A failed `prepare` or `lock_sync` escalates with reason `dependencies_unavailable`.

### 9.3 Process Isolation and OOM Behavior
A dedicated top-level systemd slice (`/etc/systemd/system/lightrail.slice`) sets `MemoryLow=14000M` so the kernel actually propagates memory protection down the cgroup v2 hierarchy (without an ancestor slice allocation, `EffectiveMemoryLow` on `system.slice` children defaults to `0`). `lightraild` enables `+cpu +memory +pids` in `sandbox/cgroup.subtree_control` and places children atomically at spawn time via Go's `SysProcAttr{UseCgroupFD: true, CgroupFD: fd}` (`CLONE_INTO_CGROUP`):

```text
lightrail.slice                MemoryLow=14000M
└── lightraild.service/        Delegate=cpu memory pids, OOMPolicy=continue
    ├── daemon/                lightraild itself (DelegateSubgroup=daemon)
    ├── llama/                 memory.low = weights + KV, memory.swap.max = 0
    └── sandbox/<command_id>/  memory.max = 768M (or profile sandbox_mem_mib),
                               memory.swap.max = 0, memory.oom.group = 1, pids.max = 256
```

* `14000M` covers the largest allowed model (`13,845 MiB`) plus the daemon (`128 MiB`).
* `memory.low` is best effort, and it guards only reclaimable memory: the weights and KV are anonymous memory in a cgroup that cannot swap (`memory.swap.max = 0`), so reclaim never takes them, protected or not. Measured on lenovo-llm on 2026-12-21 (LTRL-84, `deploy/check-memory-low.sh`): the slice's protection reaches `llama/` (`memory.events` `low` counts 117–142 with the slice, 0 with its `memory.low` at 0), but when a `system.slice` process suddenly asked for all available memory plus `1.5 GiB`, the kernel still reclaimed all `2 GiB` of `llama/`'s page cache within 2 s, at `vm.swappiness` 10 and 60 and with `3 GiB` of unprotected cache beside it. That page cache is a clean copy of the GGUF (§4.3 item 1); what keeps the model running under a real shortage is the OOM ordering below and the watchdog (§9.4).
* `memory.oom.group` kills the whole test process tree together. `OOMPolicy=continue` stops systemd from shutting down the service when that happens.
* Sandboxed processes start with `oom_score_adj = 800`, so the kernel picks them before the model if the whole host runs short.
* Sandboxed processes start with an **empty environment** plus an explicit allowlist: `PATH`, `HOME`, `TMPDIR=/tmp`, `LIGHTRAIL_WORKSPACE=/work`, `GOCACHE`, `GOMODCACHE`, `GOMAXPROCS=2`, `GOFLAGS=-p=2`, `RAYON_NUM_THREADS=2`, `MAKEFLAGS=-j2`, `LANG=C.UTF-8`. Capping build/test parallelism to `2` prevents `go test -race` from spiking 8 concurrent `compile`/`gcc` workers past `768 MiB` or hitting `pids.max = 256`. The daemon's `GOMEMLIMIT` never leaks into sandboxes.
* One sandboxed command runs at a time, and never while the model is generating.
* Cancel and timeout use `cgroup.kill`.
* **Debian 13 / AppArmor check**: Layer 2 explicitly verifies user `lightrail` can run `bwrap --unshare-all` *and* initialize loopback `127.0.0.1` (`lo`) inside the namespace so Go `httptest.NewServer` and local socket tests work.

### 9.4 Hardware Watchdog (`supervisor.go`)
Polls every 2 seconds and between turns:
* **Memory**: `MemAvailable` is only meaningful here because `llama-server` runs with `--load-mode none`, which keeps the weights in private memory. With the default memory-mapped loading, the weights count as reclaimable page cache and `MemAvailable` looks healthy even when the host is nearly full. Host-wide `/proc/vmstat` swap counters are still misleading, because they reflect `system.slice` paging. The watchdog therefore also tracks `/proc/pressure/memory` (add `psi=1` to `/etc/kernel/cmdline` if the file is missing) alongside **cgroup-scoped** `lightraild.service/memory.swap.current` and `llama/memory.stat` (`pgmajfault` rate). The model's own size is `llama/memory.stat` `anon` (or `llama-server`'s `VmRSS`), never `llama/memory.current`, which also counts the GGUF's clean page cache (about `1.2 GiB`, Question 4).
  * Start check (`MemAvailable < sandbox_mem_mib + mem_crit_mib`, `1,068 MiB` by default, or PSI `some avg10 > 10`): no new sandbox command starts. If this lasts 60 s with no sandbox running, raise a `warning` event, because the model profile no longer fits.
  * Critical (`MemAvailable < 300 MiB`, PSI `full avg10 > 10`, or sustained `llama` `pgmajfault` thrashing, meaning more than `100` major faults a second in `llama/` for at least `10 s`): the active sandbox command is killed and reported as `killed: host low on memory`, distinct from a command exceeding its own `768 MiB` limit. Thrashing also blocks new starts. With the weights in private memory and no swap for `llama/`, major faults there can only come from file-backed pages being dropped and read again; Question 4 saw 3 in a whole run, all at load.
  * Any swap in `lightraild.service/memory.swap.current` is reported once as a `warning`: the unit sets `MemorySwapMax=0`, so it means the setup is broken.
  * These limits follow the budget in §4.2 and were confirmed in Layer 0 (Question 4): the lowest `MemAvailable` seen, with the helper holding `768 MiB` and a full-context save, was `517 MiB` before the daemon's `128 MiB`. Change both sections together.
* **Temperature (pinned by `/sys/class/hwmon/hwmon*/name`)**: On the Lenovo Yoga 920-13IKB, ACPI `/sys/class/thermal/thermal_zone*` (`acpitz`) sits stagnant around `28–30°C` even when the CPU package hits `94°C` during PL2 turbo bursts. `supervisor.go` MUST resolve sensors dynamically by matching `hwmon*/name` (never `thermal_zone*`):
  * **CPU (`name == "coretemp"`, `temp1_input` / `Package id 0`)**: if the CPU package stays above `86°C` for `> 30s` (ignoring short 15–25s PL2 turbo spikes before Intel RAPL clamps to PL1), pause between turns until it falls below `76°C`.
  * **NVMe (`name == "nvme"`, `temp1_input` / `Composite`)**: Samsung PM961 composite temp warns at `77°C`; if NVMe composite exceeds `72°C`, pause heavy KV/CAS churn and emit a `warning` event.

---

## 10. SQLite Exocortex Schema (`internal/store/migrations/001_init.sql`)

Single embedded SQLite database at `/var/lib/lightrail/state.db`. Connection pool is bounded (`1` writer connection with `PRAGMA cache_size=-8192`, plus at most `2` read-only connections with `PRAGMA cache_size=-2048` -> `<= 12 MiB` total page cache). Every connection sets:
`PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000; PRAGMA mmap_size=0;` (mmap is off because a 64 MiB map would eat half the daemon's RSS budget).

```sql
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
```

---

## 11. Network Surfaces (`internal/server`)

`lightraild` serves four surfaces from one HTTP listener on port `8420`: the REST API, MCP, the OpenAI-compatible proxy, and a live dashboard.

**Access model: no login on the tailnet, with browser/SSRF guards.** This is a single-user appliance on a private tailnet, so there are no accounts or login forms. Four rules keep that safe:
1. **Bind only to `127.0.0.1` and the `tailscale0` address**, never to `0.0.0.0` or the Wi-Fi address. Tailscale already authenticates devices and encrypts traffic. Startup fails if the configured address is a wildcard. Connections to the Tailscale listener whose source is the node's **own** Tailscale address are refused: local tools use `127.0.0.1`, so such a connection can only come from a sandbox (§9.1) or a misconfigured client.
2. **Block cross-site browser requests on ALL endpoints** (`GET`/`HEAD` SSE & read routes as well as state-changing methods, including `PUT /v1/cas/blobs/{blake3}` and empty-body `POST`s like `/cancel`, `/pause`, `/resume`, `/promote`): enforce `Host` against `allowed_hosts` (which `guard.go` automatically extends with the bound `tailscale0` literal IPv4/IPv6 `host:port` and the node's Tailscale MagicDNS FQDN so phone/laptop browsers work out of the box), reject any foreign `Origin`, reject `Sec-Fetch-Site: cross-site` (when present), emit **no** `Access-Control-Allow-Origin` headers, and require `Content-Type: application/json` on JSON writes and `application/zstd` on archive uploads.
3. **`git_ref` URLs must match `allowed_source_hosts` at connect time**: LightRail resolves the host, checks the resulting IP against `allowed_source_hosts`, and pins it for `git fetch` (`http.curloptResolve`) with `http.followRedirects=false`, so DNS rebinding and redirects cannot reach another host. The API accepts no callback or webhook URLs.
4. **`local_path` workspaces** are permitted only from `127.0.0.1` or when matching an explicit `allowed_local_roots` entry.

Add bearer tokens (`auth.mode = "bearer"`) before exposing the port outside the tailnet or letting another person onto it. The config keeps `auth.mode = "none"` explicitly so a token mode can be added later.

### 11.1 Surface 1 — Task Execution, CAS & Bank REST API (`/v1/*`)

#### `POST /v1/runs` — Submit Autonomous Coding Task
```json
{
  "client_request_id": "cache-metrics-1",
  "priority": "normal",
  "workspace": {
    "type": "git_ref",
    "repo_url": "http://git-host:PORT/repos/my-service.git",
    "commit_sha": "7c9f2a1b4e8d..."
  },
  "spec": {
    "title": "Add context cancellation and TTL eviction metrics to Cache",
    "description": "Detailed task requirements in Markdown...",
    "acceptance_criteria": [
      "Cache.Get and Cache.Put record hits, misses, and evictions.",
      "All unit and race tests pass."
    ],
    "file_refs": ["internal/cache/cache.go", "internal/cache/cache_test.go"],
    "file_scope_policy": "strict",
    "test_edit_policy": "add_only",
    "allow_baseline_failures": false,
    "verify_cmds": [["go", "test", "-race", "./internal/cache/..."]],
    "scoped_notes": [
      "Use atomic.Uint64 counters, not mutex-locked map counters, on the hot path."
    ]
  },
  "budget": {
    "max_turns": 40,
    "max_verify_attempts": 6,
    "max_wall_seconds": 10800,
    "verify_timeout_seconds": 300
  }
}
```
* **Response (`202 Accepted`)**: `{ "run_id": "lr_01J...", "status": "queued", "events_url": "/v1/runs/lr_01J.../events" }`, plus `warnings` (a list of `{code, message}`) when there are any: `budget_may_not_fit` (§4.3) or `task_frame_may_not_fit` (§5.1). A warning never stops the run.
* **Phase caps (optional)**: `budget.phase_caps` overrides the active model profile's per-phase caps (§8) for this task. Every key is optional; a key left out keeps the profile's value. Unknown keys and explicit zeros are refused with `invalid_budget`, except that a `max_think_tokens` entry may be `0` (a zero-think phase). Values are checked at submission as §8 describes, against the primary's and the secondary's profiles. The receipt reports the caps each attempt used in `attempts`.
  ```json
  "phase_caps": {
    "max_plan_turns": 8, "max_act_turns": 10, "max_frame_turns": 10, "max_failed_hypotheses": 3,
    "max_think_tokens":  { "plan": 1000, "act": 250,  "diagnose": 900, "review": 250 },
    "max_action_tokens": { "plan": 512,  "act": 2048, "diagnose": 512, "review": 768 }
  }
  ```
* **Idempotent submission**: `client_request_id` is an opaque string that LightRail stores and returns but never interprets. It is optional but strongly recommended, because a dropped Wi-Fi response otherwise leads to a duplicate two-hour run. Resending the same ID with the same body returns `200` with the existing `run_id` and its current status. The same ID with a different body returns `409 request_id_conflict`. A deliberate re-run needs a new ID. The MCP tool `lightrail_run_submit` accepts the same field.
* **Companion Endpoints**:
  * `GET /v1/runs/{id}` -> Full `RunReceipt` including `status` (`queued` | `running` | `paused` | `done` | `escalated` | `failed` | `canceled`), `resolution_report`, `changed_files`, `unified_diff`, `escalation_reason`, `attempts` (§8.6), `client_request_id`, and `telemetry` (`model`, `input_tokens`, `cached_tokens`, `output_tokens`, `duration_ms` from `active_ms`, `verify_attempts`, `verify_passed`). Also includes `verification`, `evidence`, `criteria`, `baseline`, `steering`, and `recovery_count` (§8.2–8.4), plus, when they apply: `removed_tests`, `missing_subtests` (§8.2), `out_of_scope_files`, `restored_files` (files the tests changed, §2.3), `regenerated_lock_files` (§9.2), and, for `escalated` runs, `graveyard` and `failure_card` (§5.3). `changed_files` is `{created, modified, deleted}`, each a list of `{path, blake3}`; `evidence` is a list of `{test_id, origin}`, where `origin` is `existing` or `added`. `inline` runs also return `response_text` and `inline_files` (a path-to-content map built from the final manifest).
  * `GET /v1/runs/{id}/turns` -> Paginated full turn journal (`run_turns`) + `episodic_attempts` for the dashboard Timeline/Changes views.
  * `GET /v1/runs/{id}/diff` -> Live in-progress unified diff against baseline (`baseline_manifest_hash` vs latest checkpoint) plus latest failure card.
  * `GET /v1/runs/{id}/events` -> Server-Sent Events (SSE) live stream, resumable with `Last-Event-ID`: `phase_change`, `prefill_progress`, `token`, `think_cap_triggered`, `tool_call`, `tool_result`, `bank_hit`, `verify_result`, `compaction`, `steered`, `model_switch`, `recovered`, `warning`, `done`. `done` is sent exactly once, for **every** final status, and carries `status` and `escalation_reason`. `GET /v1/events` streams all runs plus system status.
  * `GET /v1/runs/{id}/artifacts` -> Downloads `tar.zst` of modified/created files + `patch.diff`.
  * `POST /v1/runs/{id}/messages` -> Steers the active run, or amends a queued one (§8.3).
  * `POST /v1/runs/{id}/cancel` -> Cleanly aborts active turn/sandbox.
  * `GET /v1/runs?status=&limit=`, `GET /v1/queue`, `PATCH /v1/queue/{id}` (priority), `POST /v1/queue/pause`, `POST /v1/queue/resume` -> Run history and queue control. Pausing lets the active run finish.
  * `POST /v1/cas/missing`, `PUT /v1/cas/blobs/{blake3}`, and `POST /v1/cas/archive` -> Content-addressed workspace upload (§2.2).
  * `GET/POST /v1/bank/entries`, `GET /v1/bank/entries/{id}?state=` (default `verified`), `GET /v1/bank/staging`, `POST /v1/bank/entries/{id}/promote`, `POST /v1/bank/entries/{id}/quarantine`, `GET /v1/bank/stats` -> Full Bank management & telemetry over REST.
  * `GET /v1/models` -> OpenAI-compatible virtual model listing (`lightrail-coder`, `lightrail-coder-verified`, `lightrail-fast`, `lightrail-plan`) plus active backing model metadata.
  * `GET /v1/health` -> Live RAM (`MemAvailable`, PSI memory pressure), CPU package temp, NVMe composite temp, active model ID, KV slot cache stats, queue depth, Wi-Fi signal/link state.
    The body, from lenovo-llm. A source that cannot be read gives `null` for its fields and a line in `errors` (omitted when empty), never a failed request. `link_quality`, `signal_dbm` and `noise_dbm` come from `/proc/net/wireless`; `noise_dbm` is `null` when the driver does not report it, as ath10k does not:
    ```json
    {
      "time": "2026-12-20T10:13:23Z",
      "memory": { "mem_available_mib": 15001.5, "psi_some_avg10": 0, "psi_full_avg10": 0 },
      "temps": { "cpu_package_c": 55, "nvme_composite_c": 30.85 },
      "active_model": null,
      "kv_files": { "count": 0, "bytes": 0 },
      "queue": { "depth": 0, "paused": [] },
      "wifi": { "iface": "wlp107s0", "operstate": "up", "link_quality": 57, "signal_dbm": -53, "noise_dbm": null }
    }
    ```

#### Final Statuses and Reason Codes
This list is complete for runs. A caller can act on these codes without reading any prose.

**Rejected requests**: an HTTP `4xx` with the code in `error.code`. A rejected submission creates no run, and a rejected steering message changes nothing.

| Code | Meaning |
| :--- | :--- |
| `invalid_request` | Malformed body, unknown field, or bad `commit_sha` |
| `request_id_conflict` | `client_request_id` was already used with a different body (`409`) |
| `invalid_criteria` | `acceptance_criteria` is not a list of at most 12 strings |
| `invalid_scope` | `strict` scope with no `file_refs` |
| `invalid_budget` | A budget value is outside its limits |
| `verify_cmd_unsafe` | A command string contains `;`, `\|\|`, a background `&`, or a newline |
| `baseline_not_parseable` | `allow_baseline_failures` with a command that has no per-test results |
| `source_not_allowed` | `repo_url` host or `local_path` is not on the allow list |
| `invalid_archive` | The uploaded archive is unsafe or too large |
| `missing_blobs` | A `cas_manifest` names files that were not uploaded |
| `message_too_long` | A steering message is over `2,000` bytes |
| `run_finished` | Steering or cancel was sent to a run that has already ended (`409`) |

**Final statuses** of an accepted run. The code is in `escalation_reason` for both `failed` and `escalated`:

| Status | Meaning | Codes |
| :--- | :--- | :--- |
| `done` | Verified result (§8.2) | |
| `failed` | The source could not be staged, or LightRail itself broke. There is no patch | `fetch_failed`, `invalid_subpath`, `submodules_unsupported`, `lfs_unsupported`, `unsafe_symlink`, `crash_loop`, `client_gone`, `internal_error` |
| `escalated` | The source was staged, but there is no verified result, including after any retry on the secondary model (§8.6). Any patch is the best partial attempt | `dependencies_unavailable`, `task_frame_too_large`, `stuck_in_phase`, `hypotheses_exhausted`, `verify_attempts_exhausted`, `turns_exhausted`, `time_exhausted`, `criteria_unmet`, `no_change_needed` |
| `canceled` | Canceled by the caller | |

### 11.2 Surface 2 — Streamable HTTP MCP Server (`POST /mcp`)
Lets any MCP client use LightRail through two tool groups:
1. **Execution & Code Intelligence Tools**:
   * `lightrail_run_submit`, `lightrail_run_status`, `lightrail_run_result`, `lightrail_run_steer`, `lightrail_run_cancel`
   * `lightrail_health`
2. **Living Capability Bank Curation Tools (For Manual + Cloud-Model Library Filling)**:
   * `bank_search { query, mode?, language?, state? }`
   * `bank_get { id, state? }` (reads full manifest, code, self-test, and telemetry)
   * `bank_upsert { id, manifest_toml, files: { ... } }` -> Runs the sandboxed `self_test` immediately, reports pass/fail, and stores a passing entry in state `staging` without disrupting the verified version.
   * `bank_list_staging {}` -> Lists diagnostic probes & patterns harvested from overnight runs waiting for curation/promotion.
   * `bank_promote { id }` / `bank_quarantine { id, reason }`

### 11.3 Surface 3 — Augmented OpenAI-Compatible Proxy (`POST /v1/chat/completions`, `GET /v1/models`)
Exposes virtual model IDs to any standard OpenAI-compatible client without exposing `llama-server` directly. Chat requests share the single model slot, so they wait in the queue at `interactive` priority (§8.3). Before forwarding to `llama-server`, `openai_proxy.go` tokenizes the rendered chat prompt and clamps `n_predict` so `prompt_tokens + n_predict <= ctx_size` (returning `400 context_length_exceeded` if `prompt_tokens` leaves fewer than `256` action tokens above the virtual model's Think-Cap, preventing mid-stream `STOP_TYPE_LIMIT_CONTEXT` cutoffs):
* `model: "lightrail-coder"` -> Single-pass augmented completion: applies tuned Think-Cap (`600 tok`), auto-injects matching passive `card` pitfalls detected from code blocks/imports in the latest user prompt (appending newly triggered cards just before the latest user turn so earlier turns' KV prefix stays cached across consecutive chat turns until another queued run claims slot 0).
* `model: "lightrail-coder-verified"` -> Text-in / text-out ephemeral workspace mode (`WorkspaceSource.type = "inline"`): materializes prompt code blocks (or newly generated files) onto NVMe scratch disk, runs `tree-sitter` + Tier-2 linters/self-tests + Capability Bank tools across multi-turn verification, and packages the verified code + concise summary back into a standard assistant text message. Disconnecting the HTTP client cancels the ephemeral run cleanly; streaming mode emits keep-alives and phase/verify progress events while waiting.
* `model: "lightrail-fast"` -> Think-Cap `0 tok` (non-thinking instant direct code output) for quick autocomplete, commit messages, or transformations.
* `model: "lightrail-plan"` -> Think-Cap `1,500 tok` optimized for architectural decomposition and root-cause analysis.

### 11.4 Surface 4 — Live Dashboard (`GET /`) and `lr watch`
A page at `http://lenovo-llm:8420/` shows what LightRail is doing right now. It is static HTML, CSS, and plain JavaScript embedded in the binary with `go:embed`: no Node build and no separate service. It works on a phone and reads the same REST and SSE endpoints as every other client.

| View | Shows | Actions |
| :--- | :--- | :--- |
| **Now** | Task title, phase, current hypothesis, turn and verify counts against budget, elapsed time, live thinking and action text, the running command and its output tail | Steer, interrupt, cancel |
| **Timeline** | One row per turn (`GET /v1/runs/{id}/turns`): tool, target, result, duration, tokens, cache misses. Markers for verifies, compactions, recoveries, and steering. Rows expand to full text | |
| **Changes** | Current diff against the baseline (`GET /v1/runs/{id}/diff`), latest failure card, attempt history | Download patch |
| **Queue** | Waiting runs with priority and estimated start | Add, reprioritize, remove |
| **System** | Model, warm `tok/s`, RAM and memory pressure, CPU & NVMe temperature and clock, disk, last 24 hours of throughput | Pause or resume the queue |
| **History** | Finished runs with outcome, `verification` strength, duration, and criteria report | Re-run *(git_ref or unpruned CAS/inline)* |
| **Bank** | Staged and quarantined entries (`GET /v1/bank/entries/{id}`) with their code and self-test results | Promote, quarantine |

* Live tokens are sent as `token` events, batched every 250 ms, **not stored in `run_events`**, and **omit the SSE `id:` field**. All persisted events emit `id: <run_events.id>`, so a reconnecting client resumes from `Last-Event-ID` with nothing missing.
* Model output and repository text are always rendered as text, never as HTML.
* During prefill, which can take minutes, the page shows progress from `llama-server`'s `return_progress`, so a working run does not look stuck.
* The dashboard must add less than 1% CPU with one viewer connected, because it shares four cores with the model.
* `lr watch [run_id]` gives the Now and Timeline views in a terminal. `lr steer <run_id> "..."` and `lr queue` cover the main actions.

---

### 11.5 Surface 5 — Local Model Administration (`/v1/admin/models*`, loopback only)

`lr model onboard`, `tune`, `list` and `activate` run on `lenovo-llm` itself and call these routes (user decision, LTRL-262). They are served **only to a connection that arrived on the loopback listener from a loopback address**. On the Tailscale listener they do not exist: a tailnet caller gets the same `404` as for any unknown route. Sandboxes cannot reach them either, because they cannot reach the host's loopback (§9). The browser guard (§11) applies as on every route.

lightraild runs each job itself, so it stays the only owner of `llama-server` and the only writer of `state.db`. Onboarding and tuning need the model's memory (§4.3) and the `llama/` and `sandbox/` cgroups only the daemon controls. A job waits for the current run to end, then stops `llama-server` and keeps it stopped while the job runs; the scheduler starts no run meanwhile. When the job ends, whether it succeeded or failed, the primary is loaded again from its profile, with any new settings. Only one job runs at a time.

| Route | Does |
| :--- | :--- |
| `GET /v1/admin/models` | Every profile with `id`, `tuning` (`speed` or `accuracy`), `ctx_size`, `eval_only` and `role` (`primary`, `secondary` or empty), plus `loaded` (the profile whose `llama-server` runs now), `reload_pending`, `held` and the current `job`. |
| `POST /v1/admin/models/onboard` | Body `{"gguf_path": "/abs/file.gguf", "id": "...", "min_ctx": 16384, "allow_small_ctx": false}`; `id` defaults to the file name without `.gguf` and has at most 91 characters, and `min_ctx` defaults to `[llama] min_ctx`. Starts a job that runs §4.3 items 1 to 3 and writes the two profiles `<id>-speed` and `<id>-accuracy` (§4.3 item 2), without a role. `202` with the job. |
| `POST /v1/admin/models/{id}/tune` | Starts a job that runs item 2 again with the profile's stored context and cache setting, and updates its tuning. `202` with the job. |
| `POST /v1/admin/models/{id}/activate` | Body `{"role": "primary"}` or `{"role": "secondary"}`. `applies` is `now`, `after_current_run` or `after_current_job` for a primary (loaded between runs), and `next_escalation` for a secondary, which is read when an escalated run is retried. |
| `GET /v1/admin/models/job` | The current or last job: `id`, `kind` (`onboard` or `tune`), `model`, `state` (`waiting`, `running`, `done` or `failed`), times, `error`, and its last `200` log lines (`log_dropped` counts the earlier ones). `404` before any job. |

Refusals use the error shape and the `invalid_request` code of §11.1, with a message that says what to do:
* `404` for an unknown profile;
* `409` for activating an `eval_only` profile, the primary as the secondary, or the secondary as the primary (move or clear the secondary first);
* `409` for a second job while one has not ended;
* `400` for a bad body or a path that is not an absolute `.gguf` file.

A job's own failure, such as a refused model or one that does not fit, is the job's `error`, not a refusal.

## 12. Deployment Layout, Configuration & Systemd Supervision on `lenovo-llm`

### 12.1 Filesystem Hierarchy
```text
/usr/local/bin/lightraild               # Go daemon binary
/usr/local/bin/lr                       # Local/remote CLI
/usr/local/bin/llama-server             # AVX2-compiled llama.cpp server binary
/usr/local/bin/ast-grep                 # ast-grep binary (do not install as `sg`)
/usr/local/bin/uv                       # Pinned uv binary for offline wheel venv creation
/usr/local/bin/lightrail-pyenv          # Lock-hashed virtualenv wrapper invoked by toolchains.toml
/etc/systemd/system/lightrail.slice     # Parent slice holding MemoryLow=14000M
/etc/systemd/system/lightraild.service  # Delegated systemd service unit
/etc/lightrail/lightrail.toml           # Host configuration
/etc/lightrail/toolchains.toml          # Language adapters
/var/lib/lightrail/
├── state.db                            # SQLite WAL exocortex database
├── models/                             # GGUF model weights
├── kv_slots/                           # NVMe KV-cache slot snapshots
├── bank/packages/<id>/<hash>/          # Immutable Living Capability Bank packages
├── mirrors/                            # Read-only bare git fetch caches
├── cas/                                # BLAKE3 content-addressed file blobs
└── runs/<run_id>/{work,scratch,tmp}/   # Ephemeral NVMe run workspaces & temp dirs (pruned by TTL)
/var/cache/lightrail/                   # gomodcache, per-repo gocache, per-lockfile virtualenvs
```

### 12.2 Systemd Units (`/etc/systemd/system/lightrail.slice` & `lightraild.service`)

```ini
# /etc/systemd/system/lightrail.slice
[Unit]
Description=LightRail Memory-Protected Appliance Slice

[Slice]
MemoryLow=14000M
```

```ini
# /etc/systemd/system/lightraild.service
[Unit]
Description=LightRail Coding Harness & Exocortex Appliance
After=network-online.target tailscaled.service ollama.service
Wants=network-online.target tailscaled.service
# Two loaded 13 GB models would exhaust RAM; After= ensures ollama stops before lightraild starts.
# Conflicts= works both ways: starting ollama also stops lightraild. Keep ollama.service disabled (§12.3).
Conflicts=ollama.service

[Service]
Type=notify
NotifyAccess=main
Slice=lightrail.slice
User=lightrail
Group=lightrail
Environment="GOMEMLIMIT=64MiB"
ExecStart=/usr/local/bin/lightraild --config /etc/lightrail/lightrail.toml
Restart=always
RestartSec=3s
TimeoutStartSec=120s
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
MemoryLow=14000M

# Protects the daemon and model. Sandboxed processes raise their own score to 800.
OOMScoreAdjust=-200
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

* There is deliberately no unit-wide `MemoryMax` or `MemoryHigh`. The model's weights count toward the unit, so a cap near total RAM would throttle the model itself. Limits belong on the sandbox cgroups.
* During startup crash recovery or a slow model load, `lightraild` sends `EXTEND_TIMEOUT_USEC` (via `sd_notify`) so `TimeoutStartSec=120s` does not stop it. This does not affect `WatchdogSec=30s`, which starts counting only after `READY=1`. `READY=1` is therefore sent only when initialization is complete, and later model loads or switches run outside the scheduler loop so watchdog pings continue.
* On `SIGTERM`, `lightraild` finishes or abandons the current action, saves the KV slot if time allows, and exits. Recovery works even if none of that happens.
* If the Tailscale address is not up at boot, the daemon serves on loopback and retries the tailnet bind every 5 seconds.
* The watchdog ping comes from the scheduler loop, not a separate timer, so a hung engine is actually restarted. Long prefills must not block that loop.

### 12.3 Host Provisioning
As of 2026-12-16 the host has `git`, `python3`, `apparmor`, and Ollama, but not the tools below. It also has Debian's own `/usr/bin/sg`, a login utility, so the ast-grep binary is installed and called as `ast-grep`, never `sg`.

| Need | Source |
| :--- | :--- |
| `bubblewrap` (0.11+ for `--overlay`), `slirp4netns`, `ripgrep`, `python3-venv`, `python3-pytest`, `gcc`, `libc6-dev` | Debian packages. `gcc` is required by `go test -race`. |
| `go` (1.24+) | Debian package or pinned upstream tarball |
| `ruff`, `ast-grep`, `uv` | Pinned release binaries with recorded checksums |
| `llama-server` | Built on the host from the pinned commit with AVX2 |

* **Disable Ollama**: `systemctl disable --now ollama`. If both units are enabled, they conflict at boot and which one starts is not guaranteed. To run an Ollama benchmark, stop `lightraild` first and start it again afterwards. The `gpt-oss:20b` baseline file must be copied into `/var/lib/lightrail/models/`, not read from Ollama's own directory.
* Create the `lightrail` system user and give it ownership of `/var/lib/lightrail` (initially staged under `admin`).
* `lightraild` needs CGO for `tree-sitter` and SQLite (`mattn/go-sqlite3`, built with `-tags sqlite_fts5`). Build it on `lenovo-llm`, or with an x86-64 cross-compiler if building on an ARM machine.
* Verify AppArmor + `bwrap --unshare-all` + `lo` (`127.0.0.1`) under user `lightrail` during Layer 2 setup.
* Languages beyond the built-in grammars require a rebuild. New Tier-2 toolchains do not.

### 12.4 Host Configuration (`configs/lightrail.example.toml`)
```toml
[server]
bind_loopback       = "127.0.0.1"
bind_tailscale_iface = "tailscale0"
port                = 8420
allowed_hosts       = ["127.0.0.1:8420", "localhost:8420", "lenovo-llm:8420"] # auto-extended with tailscale0 IPs & MagicDNS FQDN
allowed_source_hosts = ["100.64.0.0/10"]          # Git hosts LightRail may fetch from; default is any tailnet peer
allowed_local_roots = []                          # Remote local_path disabled by default

[auth]
mode                = "none"                      # "none" on private tailnet | "bearer"

[llama]
bin                 = "/usr/local/bin/llama-server"
pinned_commit       = "e14727229fb6b5abacc03f2e4d77e02a3f30b861"
host                = "127.0.0.1"
port                = 8081
min_ctx             = 16384
load_mode           = "none"                      # required by the [watchdog] memory limits (§9.4)
escalation_retry    = true                        # retry escalated runs once on the secondary model (§8.6)

[queue]
chat_max_wait_s             = 60
preempt_background_for_chat = false
idle_evals                  = false

[sandbox]
default_mem_mib     = 768
verify_timeout_s     = 300                        # default for budget.verify_timeout_seconds
verify_timeout_max_s = 1800
archive_max_mib      = 512                        # unpacked size limit for POST /v1/cas/archive
pids_max            = 256
allow_python_sdist  = false

[watchdog]
mem_crit_mib        = 300                         # new sandboxes need default_mem_mib + mem_crit_mib available
cpu_pause_c         = 86
cpu_resume_c        = 76
nvme_warn_c         = 72

[retention]
workspaces_days     = 3
turns_events_days   = 30
ast_blobs_days      = 60
mirrors_idle_days   = 90
gocache_max_gib     = 4
gomodcache_max_gib  = 4
venvs_max_gib       = 4
min_free_disk_gib   = 20
```

### 12.5 Running 24/7
* **Queue**: overnight work is submitted as `background`, so daytime `interactive` work goes first once the active run finishes.
* **Idle time**: when the queue is empty, LightRail may run evals at `background` priority if `idle_evals = true` (default `false`).
* **Retention & Cache Quotas**: workspaces `3 days`; turns, events, and diffs `30 days` after the run finishes; run summaries (including `client_request_id`) indefinitely; KV files until their run ends; `run_manifests` rows `30 days` after their run finishes, and never for an unfinished run; manifests once no `run_manifests` row references them **and** they are at least 24 hours old; CAS blobs once no manifest references them **and** they are at least 24 hours old, so uploads still waiting for their run are safe. A `cas_manifest` submission records its `run_manifests` row in the same transaction that queues the run; unreferenced `ast_blobs` `60 days`; idle `mirrors/` `90 days`; `GOCACHE`, `GOMODCACHE`, and `venvs/` LRU-evicted above `4 GiB` each. If free disk falls below `20 GiB`, prune the oldest caches/workspaces first and stop accepting runs if that is not enough.
* **Updates**: `unattended-upgrades` is installed on the host, but on Debian 13 `apt` + `initramfs-tools` (`dracut-install` / `zstd`) can spike `400–900 MiB` inside `system.slice`. Provision an `apt-daily-upgrade.service` drop-in with `ExecStartPre=lr queue pause --reason=maintenance --wait-idle --timeout=3h` and `ExecStopPost=lr queue resume --reason=maintenance` (on timeout the upgrade is skipped until the next scheduled run) so kernel/initramfs upgrades never compete for RAM with a `12.86 GiB` model + `768 MiB` sandbox. A reboot mid-run is handled by crash recovery.

---

## 13. Ordered Implementation Layers

Each layer is tested before the next builds on it.

0. **Layer 0 — Feasibility Spike (throwaway code, before anything else)**:
   * Build the pinned `llama-server`. Using one thinking model and one non-thinking model, script a 10-turn append-only **token-ID** conversation (`stream: true`, `return_tokens: true`, `return_progress: true`, typed `grammar_triggers`, `preserved_tokens`, trigger-prefixed GBNF `root`) and answer:
     1. Does each turn evaluate only its new tokens (**`timings.prompt_n <= len(new_tokens) + 32`**, not top-level `tokens_evaluated`), including on `gpt-oss` with its sliding-window attention, and does `--ctx-checkpoints 2` allow single-turn rewind after a simulated truncation?
     2. Does restoring the Zone 1 KV file actually avoid re-prefill — measured via **`timings.prompt_n`** on the **subsequent** `/completion` request (testing whether SWA models need `--swa-full` to prevent silent checkpoint drops), and how long does restore take?
     3. Does token-ID `/completion` prevent special-token injection (`parse_special: false` on repo code containing `</think>` / `<|end|>`), does `client.go` cleanly filter progress chunks (which carry `tokens: [0]` at the pin, not `[-1]`) and trailing EOG tokens, does dropped-token repair rebuild the exact array when the model writes multi-token emoji and CJK characters, does an exhausted `gpt-oss` budget force all the way into the `final` channel, does Harmony trigger cleanly on `<|channel|>final<|message|>` (with `root` consuming the replayed trigger) even when `analysis` is skipped, and does the unarmed-start-tag guard handle missing start tags?
     4. What is peak memory (and cgroup `llama/memory.stat` `pgmajfault` + `memory.swap.current`) with a full context, `--load-mode none`, and a `768 MiB` memory-touching process running, and does `MemAvailable` stay above `300 MiB`?
     5. What are the heat-soaked `tok/s`, with and without each `--spec-type` mode **while phase grammar and reasoning-budget fields are active**?
   * Include the primary, `Qwen3-Coder-30B` (`UD-IQ3_XXS`), and the secondary, `gpt-oss-coder` (§4.2). If `gpt-oss-coder`'s GGUF loads in the pinned build, it also covers the Harmony and sliding-window answers.
   * **Exit gate**: if 1, 2, or 3 fails for a model (even with `--swa-full` where applicable), drop that model or revise §5 before building Layer 1.
   * **Results (2026-12-19, `spike/q*.md` on branch `ltrl-11`)**: both models pass all five questions, and this spec has been corrected to match (LTRL-256):
     1. Every turn evaluated only its new tokens, on both models; a one-turn rewind re-read 18 tokens on `Qwen3-Coder` and 25 on `gpt-oss` with `--ctx-checkpoints 2` (§4.4).
     2. Zone 1 restores were exact, `gpt-oss` included without `--swa-full`; the Zone 1 file can be saved after a prefill-only request (§5.1).
     3. `parse_special: false` alone does **not** stop special-token injection, so untrusted text goes through `SafeTokenizer`; progress chunks carry `tokens: [0]`; dropped-token repair was exact (§4.1 item 4). The `gpt-oss` think-cap needed `<|constrain|>` as an end tag and trigger, the unarmed guard must look for a trigger rather than `{`, its retry must be zero-think, and `<think>` models that never generate `<think>` need a client-side budget (§4.4).
     4. Peak memory fits the budget, with `89 MiB` above the kill threshold in the primary's worst case (§4.2).
     5. Every speculative mode was stable under the grammar and budget; only `ngram-mod` 8/16 on `gpt-oss` was faster (§4.1 item 3, §4.3 item 2).
1. **Layer 1 — Store, Config, Cgroups & Hardware Supervisor (`internal/store`, `internal/llama`, `internal/tuner`, `internal/sandbox/cgroup.go`, `internal/server/guard.go`)**:
   * `lightrail.slice` + delegated cgroups (`EffectiveMemoryLow > 0` verified on `llama/` by its `low` events, `deploy/check-memory-low.sh`; best effort, §9.3) and `CLONE_INTO_CGROUP` spawn. These come first because the RAM fit probe and watchdog read them.
   * Migrations, bounded SQLite pool, `llama-server` supervisor, token-ID `/completion` + `/tokenize` + `/slots` client, think-cap fields, trigger-prefixed GBNF builder, `hwmon`-pinned (`coretemp`/`nvme`) & cgroup-scoped watchdog, and `lr model onboard` / `lr model tune` across the staged GGUFs using a standalone bounded memory-touching helper (no dependency on later layers; `lr model eval` arrives in Layer 4).
   * `guard.go` (Tailscale host auto-allow, own-address refusal, cross-site rejection on reads and writes) and a minimal listener on `8420` that serves only `/v1/health`. Layer 2 needs a real port to prove that sandboxes cannot reach it.
2. **Layer 2 — Sandbox & Workspace Engine (`internal/sandbox`, `internal/workspace`)**:
   * `bwrap` profiles with NVMe `TMPDIR` and overlay mounts, `lightrail-pyenv` + `prepare` + `prepare_sync`, all four workspace sources (`git_ref`, `cas_manifest` / `archive`, `local_path`, `inline` staging), `git_ref` fetcher (Smart HTTP + stored refs + resolved-IP SSRF pinning + redirect block + submodule and LFS rejection + `subpath`), CAS, root-contained file I/O, manifests and checkpoints, file scope policy, diff and artifact bundler.
   * Tests must include: a process exceeding `768 MiB` while the model keeps running, `go test -race` passing inside `768 MiB` with `GOMAXPROCS=2`/`GOFLAGS=-p=2`, `httptest.NewServer` inside `bwrap --unshare-all` (verifying `lo` works under Debian 13 AppArmor), a codemod or escaping symlink that is detected and rolled back, a baseline test that rewrites a tracked file without changing the baseline manifest or the patch, a second fetch of a nearby commit that does not download the history again, `go vet` and `go doc` on a standard package missing from `GOCACHE`, a `go.mod` edit after which `go.sum` is regenerated and the build passes offline, and a `prepare` command that can download a Go module but cannot connect to ports `8420` or `8081` on the host through loopback, the `slirp4netns` gateway, or the Tailscale address.
3. **Layer 3 — Code Intelligence & Verification (`internal/codeintel`, `internal/verify`)**:
   * Tier-0 search/read/replace (including `kind: files` & directory `outline`), Tier-1 `tree-sitter` symbol graph (explicit `.Close()` + `malloc_trim(0)` leak test) and `<5 ms` syntax gate, `test_edit_policy` (needs the Tier-1 ASTs), Tier-2 toolchain runner, POSIX-lexed `verify_cmds` JSON/JUnit injection + `pipefail` compound-shell fallback + unsafe-command rejection + baseline test-diff runner (`fail_to_pass` / `new_symbol_only`), and failure card compressor.
   * Tests must include the known ways to fake a pass: a new Go `TestMain` that exits 0, a new `conftest.py` that skips everything, a deleted or skipped baseline test, and an edited golden file. Each must be rejected or fail VERIFY.
4. **Layer 4 — Engine, Recovery & Basic Visibility (`internal/memory`, `internal/engine`, REST + SSE, `cmd/lr`)**:
   * Append-only token-ID arena, per-frame compaction, registers, turn-uniqued `frame_id`-keyed focus frames, bounded state machine (`DIAGNOSE` + forced turn-8 `commit_plan`), queue (and the `apt-daily-upgrade` idle guard that uses it), steering/amend, crash recovery, `/v1/runs` with the reason codes in §11.1, `lr watch`, and the dashboard's Now and Timeline views.
   * **Starter eval set**: ten Go and Python tasks in `evals/`, run through `lr model eval`. Layer 5's Bank comparison and the choice of default model both use it.
   * The `kill -9` tests in §8.4 (random mid-run kills, deterministic panic on an uncommitted action -> `crash_loop`, child-frame compaction + pop recovery, `push_focus -> pop_focus -> push_focus` recovery, and a kill between the end of VERIFY and its commit) must pass. This is the first usable version; run real tasks on it before continuing.
5. **Layer 5 — Capability Bank (`internal/bank`, `seed_bank/`)**:
   * Store (`rowid_id` integer PK + `UNIQUE (id, state)`, immutable packages, per-run pins, sanitized FTS5), sandboxed runner (`toJSON` `ast-grep` template escaping), harvester, Tier A Core Seed (6 entries). Measure the Bank on versus off (`lr eval compare --bank on,off`), then add Tier B (10 entries including Go `go/types` tools) and re-measure.
6. **Layer 6 — Remaining Surfaces**:
   * MCP server, OpenAI chat proxy (including `lightrail-coder-verified` and its `inline` text replies; `/v1/models` + context-headroom clamping + trailing card injection + disconnect cancellation), remaining dashboard views, and the full Go and Python `evals/` suite.

---

## 14. Changes From v6

v7 fixes the problems found in the v6 review. The design and all field names that callers use are unchanged. New fields are additions only.

| Area | Change | Section |
| :--- | :--- | :--- |
| Verify rule | Tests that passed on baseline must still run and pass, so disabling tests cannot produce `done` | §8.2 |
| Test protection | Golden files and pytest settings are protected; new `TestMain` and `conftest.py` are blocked under `add_only` | §6.3, §8.2 |
| Evidence | Only `existing` tests count as independent proof; tests the model wrote always need review | §8.2 |
| Git mirror | Fetches store a ref, so each new commit no longer downloads the whole history | §2.2 |
| Go cache | Linters, probes, and doc lookup get a throwaway overlay instead of a read-only cache | §9.1 |
| Dependencies | New `lock_sync` step and `prepare_sync` profile, so jobs can add a dependency | §6.3, §9.2 |
| Models | KV sizes calculated for each model; two staged files cannot fit and need smaller versions | §4.2 |
| Benchmarks | Updated results; `gpt-oss-coder` is now a conditional candidate | §4.2 |
| Focus frames | Frame turns have their own limit and no longer collide with the planning cap; notes written in a frame reach the parent | §5.2, §8 |
| Crash recovery | The attempt record and steering state commit together with their turn | §5.3, §8.4 |
| Steering | Late messages return the run to `PLAN`; messages have a size limit; amended commands get a baseline | §8.3 |
| Compaction | The compacted block is now guaranteed to fit its target | §5.1 |
| Truncation | One rule for every case; the branch that could never run is gone | §4.4 |
| VERIFY timeout | Callers can raise it per job with `verify_timeout_seconds` | §9.1, §11.1 |
| API contract | Archive upload endpoint, `inline` receipt fields, all `file_scope_policy` values, and a complete list of reason codes | §2.2, §2.3, §11.1 |
| Schema | The root frame can be stored; quarantining an entry twice no longer fails | §7.3, §10 |
| Build order | `guard.go` moves to Layer 1 and the upgrade guard to Layer 4; every workspace source has a layer | §13 |
