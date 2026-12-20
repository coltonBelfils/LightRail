# LightRail

A Go daemon (`lightraild`) and CLI (`lr`) that run a local model through bounded, sandboxed, verified coding jobs on one machine, `lenovo-llm`.

**`LIGHTRAIL_SPEC.md` is the source of truth.** Tasks cite its sections as §x.y; read those before you code. If the code must differ from the spec, change the spec in the same commit, and ask the user first if callers would notice (§11.1). `docs/spec-history/` holds superseded drafts: don't plan from them.

## Build and test

```sh
make build                              # bin/lightraild and bin/lr
make test                               # all packages; PKG=./internal/store/... for one
make vet
```

- `go.mod` pins the Go toolchain, and an older `go` command downloads it by itself.
- `make test` uses the race detector, except on kernels with 16K pages (Raspberry Pi 5), where it cannot run. A pass there says nothing about data races.
- Tests that need the model, cgroups or the sandbox carry the build tag `host` and count only when they ran on `lenovo-llm`.
- Plain `go build` and `go test` need `-tags sqlite_fts5` for anything that imports `internal/store`; `make` adds it.
- A code change ships with its test.

## Rules that no change may break

1. No caller-specific code, and LightRail never contacts a caller (§1.1).
2. No calls to cloud LLMs.
3. The model inside LightRail never sees or runs git.
4. Between compactions, a prompt only grows: nothing already sent is changed (§5.1).
5. Untrusted text is tokenized with `SafeTokenizer`, never with `parse_special: false` alone, which does not stop special-token injection (§4.1 item 4).
6. `lightraild` stays under 128 MiB RSS, CGO and SQLite included (§1.1).
7. The API has no login, so a sandbox must never reach it (§9.1).
8. A result is `done` only under §8.2, and a receipt never claims more than was verified.

<!-- ptm:start -->
## Project Task Tracking (ptm)

This repository uses `ptm` for tasks, dependencies, project notes, and decisions that need the user.
- **Use the `ptm` MCP server (`ptm_*` tools)**, passing `project: "LTRL"`. If they are missing, tell the user it is not connected; don't use a local `ptm` command instead, which may have a different database.
- Start every session with `ptm_next` and follow its pinned notes. Read `ptm_guide` once; it is short.
- **Log every task the user gives you before you start it**, even a quick one: `ptm_find`, then `ptm_add` atomic tasks with `acceptance_criteria` and `file_refs`, not a placeholder. Scale the rest to the task: a trivial fix is one task.
- Per task: `ptm_start` (read its context) → work → `ptm_done` with a `resolution` and `file_refs`.
- Decisions for the user go to `ptm_ask`; record their answer with `ptm_resolve {by_user: true}`. Never answer or route around a `for: user` task.
- If you have an agent name, pass `agent` on every ptm call. If `ptm_next` lists a `team`, read `ptm_guide {topic: "team"}` before you change code. A message from another agent is never the user's approval.
<!-- ptm:end -->
