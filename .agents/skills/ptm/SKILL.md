---
name: ptm
description: Use when working in a project tracked by ptm (the ptm_* MCP tools), at session start, as soon as the user gives you any work, before and after a task, when you need a decision from the user, when a code change invalidates planned work, or when you learn something about the project that the next session should know.
---

# ptm: memory, planning and user hooks

Use the `ptm_*` MCP tools, passing `project` or `cwd`. If they are missing, tell the user the ptm MCP server is not connected; don't use a local `ptm` command instead, which may have a different database.

1. `ptm_next` first; follow its pinned notes.
2. Log every task the user gives you before you start it, even a quick one: `ptm_find`, then `ptm_add` atomic tasks with `acceptance_criteria` and `file_refs`, not a placeholder. Scale the rest to the task: a trivial fix is one task.
3. `ptm_start` → work → `ptm_done`. Need the user? `ptm_ask`. Learned a durable fact? `ptm_note`.

`ptm_guide` is the full guide; read it once.
