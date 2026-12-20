# Question 4: peak memory at full context with a 768 MiB sandbox command (LTRL-69)

Spec §13 item 0.4, §4.2, §9.3, §9.4.
Run on lenovo-llm, 2026-12-19, pinned llama.cpp e14727229, 15 W,
`--load-mode none`, `-c 16384`.

**Both models pass.** MemAvailable stayed above the 300 MiB kill threshold
in every phase, including a full-context slot save made while the helper
held 768 MiB. Neither model paged:

- no swap in the unit;
- no `pgmajfault` growth in `llama/`;
- no `oom`, `oom_kill` or `low` event in any cgroup;
- PSI memory `full avg10` never above 0.18 after load.

| | Qwen3-Coder-30B UD-IQ3_XXS | gpt-oss-20b mxfp4 | §4.2 budget |
|---|---:|---:|---:|
| cache settings | fa off, q8_0 K, f16 V, `-ub 128` | fa on, q8_0 K and V | |
| tokens in the slot at full context | 16,162 | 16,215 | |
| llama-server peak RSS (VmHWM) | **13,793 MiB** | **13,609 MiB** | ≤ 13,845 |
| of which added while filling the context | 287 MiB | 126 MiB | |
| MemAvailable, model loaded, empty context | 1,606 | 1,641 | |
| MemAvailable, full context, idle | **1,325** | **1,520** | 1,172 |
| MemAvailable, helper holding 768 MiB | **550** | **741** | 404 |
| MemAvailable, helper + full-context slot save (lowest seen) | **517** | **726** | ≥ 300 |
| helper's cgroup at its peak (`memory.max` 768M) | 765 | 765 | 768 |
| unit `memory.swap.current`, max | 0 | 0 | 0 |
| `llama/` `pgmajfault` growth, whole run | 3 (all at load) | 0 | none sustained |
| slot file at full context | 1,160 MiB, saved in 703 ms | 207 MiB, 121 ms | |

## How it was run

`spike/q4-run.sh` starts the harness as a transient unit laid out like
§12.2's `lightraild.service`:

- `Slice=lightrail.slice`;
- `Delegate=cpu memory pids` and `DelegateSubgroup=daemon`;
- `MemorySwapMax=0`, `MemoryLow=14000M`, `OOMScoreAdjust=-200`,
  `OOMPolicy=continue`.

For the run, `lightrail.slice` was a runtime copy of §12.2's slice in
`/run/systemd/system`, with `MemoryLow=14000M`. It was removed afterwards.

`-memprobe` (`spike/harness/memprobe.go`) builds §9.3's tree under the
unit:

| cgroup | holds | settings |
|---|---|---|
| `daemon/` | the harness (about 11 MiB) | |
| `llama/` | `llama-server`, started straight into the cgroup with `CLONE_INTO_CGROUP` | `memory.swap.max 0`, `memory.low 13845M` |
| `sandbox/helper-N/` | the helper | `memory.max 768M`, `memory.swap.max 0`, `memory.oom.group 1`, `pids.max 256` |

The helper is the harness binary run with `-touch-mib 768`. It sets
`oom_score_adj` to 800 and writes to anonymous pages until its cgroup is
within 4 MiB of `memory.max`. It holds them until it is told to stop. It
is the "standalone memory-touching helper" of §4.3's RAM fit probe.

```sh
# on lenovo-llm, as lightrail
cd ~/lightrail-build && go build -o ~/spike/bin/harness ./spike/harness
# as admin, with /run/systemd/system/lightrail.slice in place
spike/q4-run.sh lr-q4-qwen -memprobe -model qwen3-coder -context LIGHTRAIL_SPEC.md -chunk-bytes 12000
spike/q4-run.sh lr-q4-oss  -memprobe -model gpt-oss     -context LIGHTRAIL_SPEC.md -chunk-bytes 12000
```

Every 250 ms the probe records these in `.mem.jsonl`:

- host: MemAvailable, Dirty, Writeback, swap and PSI;
- cgroups: the unit's `memory.current` and `memory.swap.current`;
  `llama/`'s `memory.current`, its `memory.stat` (`anon`, `file`,
  `file_dirty`, `pgmajfault`) and `memory.swap.current`; the sandbox's
  `memory.current`;
- `llama-server`: VmRSS and VmHWM.

The run goes through these phases:

| phase | what happens |
|---|---|
| `loaded` | 20 s idle |
| `fill` | the spec in 12 kB parts, 16-token replies, until about 150 tokens are left |
| `full` | 30 s idle |
| `helper` | the helper fills its cgroup; 30 s later a 64-token generation runs; 30 s more |
| `save` | `POST /slots/0?action=save` |
| `helper-hold`, `helper-after-save` | a second helper, and a second save to a new file while it holds its memory |

## Against the budget

§4.2 reserves 600 MiB for the OS and 128 MiB for `lightraild`, which was
not running here. Its expected available memory is:

- 1,172 MiB with no sandbox: 15,745 − 13,845 − 600 − 128;
- 404 MiB with one sandbox at 768 MiB.

Qwen comes within 65 MiB of the model ceiling. Its peak RSS of 13,793 MiB
is weights, KV and compute buffers together. The measurements agree with
the budget:

- **No sandbox:** 15,745 − 13,793 = 1,952 MiB is left. 1,325 was
  available, so the OS and the harness took about 630 MiB, against the 600
  reserved. With the daemon's 128 MiB, about 1,197 would be available; the
  budget says 1,172.
- **With the helper:** 550 − 128 = about 422 MiB; the budget says 404.
- **Worst case:** the helper plus a full-context save, 517 − 128 = about
  389 MiB. That is 89 MiB above the 300 MiB threshold. **The budget holds
  for the primary model, with little to spare.**

gpt-oss has about 200 MiB more room at every step. Under `llama-server`
it does fit the budget, unlike in Ollama, where §4.2 records available
memory falling to 99 MiB and up to 1,094 MiB swapped (see LTRL-233). This
run measured gpt-oss without `--swa-full`, which LTRL-65 and LTRL-66 found
it does not need. With `--swa-full` it would have about 210 MiB less.

**Most of the KV cache is committed at load.** RSS grew by only 287 MiB
(Qwen) and 126 MiB (gpt-oss) between the empty and full context. So a
model's peak can be read soon after load, but only with the context
filled is it the true figure. §4.3's probe fills the context first, which
is right.

## The slot save at full context (§8.3)

LTRL-66 worried that a full-context save would put about 1.15 GiB of dirty
pages into a host with about 1.3 GiB available. It does not:

- **Qwen:** the 1,160 MiB file was written in 0.7 s. Dirty plus Writeback
  peaked at 193 MiB, or 86 MiB with the helper running. MemAvailable fell
  by at most 20 MiB: 1,325 → 1,305 alone, 535 → 517 with the helper.
- **gpt-oss:** 207 MiB in 0.12 s. Dirty peaked at 146 MiB, and MemAvailable
  fell by at most about 45 MiB: 1,520 → 1,475 alone, 741 → 726 with the
  helper.

The written file stays in the page cache, charged to `llama/` as `file`
(Qwen: 211 → 946 MiB). It is clean and reclaimable, and deleting the file
frees it. With the helper running, the kernel reclaimed it as it went:
`file` stayed near 190 MiB.

**§8.3's `preempt_background_for_chat` can default on, as far as memory is
concerned.**

## Things Layer 1 must get right

1. **`llama/memory.current` and `memory.peak` are not the model's
   footprint.** With `--load-mode none` the weights are read with `read()`,
   so the GGUF also sits in the page cache, charged to `llama/` (about
   1.2 GiB after load). Clean cache is reclaimable, so MemAvailable already
   counts it.
   - Qwen: `memory.peak` was 14,846 MiB against a 13,793 MiB RSS.
   - The kernel dropped it to about 200 MiB when the helper needed room,
     with no major faults.

   The onboarding probe and the watchdog should judge the model by
   `memory.stat` `anon` (or VmRSS), and the host by MemAvailable. Do not
   use `llama/memory.current`.
2. **`llama/`'s `memory.low` is effectively unused.** With swap off for
   the unit, only file cache in `llama/` can be reclaimed, and reclaiming
   it costs nothing here.
   - No `low` event fired in the full-context runs.
   - The 4,096-context smoke test, which is not in the table, logged 25
     `low` events. That is cache being reclaimed while it sat under the
     setting. It does no harm.

   Setting `memory.low` = weights + KV, as §9.3 does, is harmless and need
   not be exact.
3. **`memory.oom.group` and the 768M limit behaved as §9.3 expects.** The
   helper's own runtime counts against its limit: it could touch 757–760
   MiB before the cgroup reached 764–765 MiB. A test command gets slightly
   less than 768 MiB of its own data.
4. **The 300 MiB floor is the real limit for Qwen.** The worst case with a
   daemon is about 389 MiB. Anything that adds memory pushes it toward 300:
   - a larger compute buffer (`-ub` above 128);
   - `--swa-full` on a sliding-window model;
   - a daemon above 128 MiB;
   - a second resident process.

   Keep §4.2's reserve as it is. Do not add a second sandbox slot.

## Also seen: speed at full context (for LTRL-70)

The fill turns show how prompt and generation speed fall as the context
grows. Each row is server-reported tok/s, 15 W, not heat-soaked:

| context | Qwen prompt | Qwen gen | gpt-oss prompt | gpt-oss gen |
|---:|---:|---:|---:|---:|
| ~3k | 17.8 | 4.5 | 18.0 | 5.0 |
| ~10k | 9.1 | 2.6 | 14.2 | 3.0 |
| ~16k | 5.6 | 2.0 | 11.0 | 2.2 |

The figures are from 16-token replies, so read the generation numbers
loosely. The 64-token reply at 16.1k ran at 2.3 tok/s on both models.

Qwen's prompt speed falls fastest, because flash attention is off.
Re-reading 8k tokens at depth costs more than §5.1's flat "~17 tok/s"
suggests.

## Files

- `spike/harness/memprobe.go`: the probe and the helper (`-memprobe`,
  `-touch-mib`). `memprobe_test.go` tests the summary and the cgroup file
  reader.
- `spike/harness/server.go`: `ServerOptions.CgroupDir` starts
  `llama-server` in a cgroup with `CLONE_INTO_CGROUP`.
- `spike/q4-run.sh`: the unit.
- Logs: `spike/logs/q4/`.
  - `*.memsummary.json`: per-phase summary.
  - `*.mem.jsonl.gz`: every sample.
  - `*.turns.jsonl`: the turns.
  - `*.server.log`: `llama-server` output.
  - `lr-q4-*.txt`: console output.
