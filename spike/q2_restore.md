# Question 2: does restoring the Zone 1 KV file avoid re-prefill? (LTRL-66)

Spec §13 item 0.2, §4.1 item 2, §5.1, §5.2, §8.3, §8.4.
Run on lenovo-llm, 2026-12-19, pinned llama.cpp e14727229, CPU at 15 W.

**Answer: yes, for both models, and gpt-oss does not need `--swa-full`.**

After every restore, the next `/completion` evaluated exactly
`len(prompt) − n_restored` tokens: only what was appended after the restored
point. This held in all three cases tested:

- a Zone 1 file restored after more turns;
- a run restored after an unrelated chat took the slot;
- a run restored from disk into a freshly restarted llama-server.

A restore takes milliseconds. Reading the same tokens again takes minutes.

| model | file per 1k tokens | Zone 1 (~2.5k tokens) restore | 8k-token restore, warm / cold | re-reading 8k tokens |
|---|---:|---:|---:|---:|
| Qwen3-Coder (fa off, q8_0 K, f16 V) | 71.8 MiB | 86 ms | 178 / 345 ms | ~10.3 min |
| gpt-oss (§4.1 flags) | 13.1 MiB | 11 ms | 27 / 142 ms | ~7.9 min |

**§8.3 chat preemption is worth building.** Pausing a background run
costs one save and one restore:

- Qwen at 8k tokens: 0.4 s to save, 0.35 s to restore from disk.
- Qwen at a full 16k context: about 0.8 s to save and 0.7 s to restore,
  scaled from the same rates.

Rebuilding the same cache by prefill would take 10+ minutes. One caveat is
under "Notes for the spec" below: memory during a large save was not
measured. LTRL-69 should measure it.

## How it was run

`spike/harness -restore` (added on this branch, `restore.go`) ran three
cases. In each, only the following request's `timings.prompt_n` decides the
result. A restore can report success and still be dropped.

1. **Zone 1 (§5.1 compaction, §5.2 focus frames).**
   - The system message carries a ~2,400-token task frame: the first 8 KB
     of `internal/*/*.go`.
   - A prefill-only request (`n_predict` 1, its token discarded) fills the
     cache, and the slot is saved as `…-zone1.bin`.
   - Three turns follow, one of them a ~300-token file part. Together they
     take the conversation past gpt-oss's ~768-cell sliding-window cache.
   - Then `…-zone1.bin` is restored, a compaction-like block is appended
     (registers, tombstones, a question), and the model generates.
2. **Pause for chat (§8.3).**
   - The run grows to about 8k tokens with more file parts, and the slot is
     saved as `…-run.bin`.
   - An unrelated chat (a new system prompt and question) takes the slot.
   - `…-run.bin` is restored and the run's next turn is generated.
3. **Restart (§8.4 crash recovery).**
   - llama-server is stopped and started again.
   - `…-run.bin` is flushed and dropped from the page cache
     (`fadvise DONTNEED`), so the restore reads the NVMe.
   - The file is restored and the run continues from the saved point.

```sh
go run ./spike/harness -model qwen3-coder -out ~/spike/logs/q2 -restore -chunk-bytes 8000 -context 'internal/*/*.go'
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q2 -restore -chunk-bytes 8000 -context 'internal/*/*.go'
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q2 -restore -chunk-bytes 8000 -context 'internal/*/*.go' -server-arg=--swa-full
```

The logs are in `spike/logs/q2/`. `*.turns.jsonl` has one line per request,
and its `restored` field is the `n_restored` just before it.
`*.slots.jsonl` has each save and restore, with the server's `save_ms` or
`restore_ms`, the HTTP wall time and the file size. The slot files were
deleted afterwards.

## Results

### The request after each restore

`expected` = `prompt − restored`: what is left to evaluate if the restore
was honoured. A dropped restore would show `prompt_n` close to `prompt`.

| model | after | prompt | restored | expected | prompt_n | cache_n |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Zone 1 restore | 2,649 | 2,518 | 131 | **131** | 2,518 |
| Qwen | chat, then run restore | 7,953 | 7,925 | 28 | **28** | 7,925 |
| Qwen | restart, cold restore | 7,950 | 7,925 | 25 | **25** | 7,925 |
| gpt-oss | Zone 1 restore | 2,711 | 2,582 | 129 | **129** | 2,582 |
| gpt-oss | chat, then run restore | 8,112 | 8,087 | 25 | **25** | 8,087 |
| gpt-oss | restart, cold restore | 8,109 | 8,087 | 22 | **22** | 8,087 |
| gpt-oss `--swa-full` | Zone 1 restore | 2,711 | 2,582 | 129 | **129** | 2,582 |
| gpt-oss `--swa-full` | chat, then run restore | 8,065 | 8,040 | 25 | **25** | 8,040 |
| gpt-oss `--swa-full` | restart, cold restore | 8,062 | 8,040 | 22 | **22** | 8,040 |

Every restore was honoured exactly. Every other request in the three runs
also met Question 1's reuse rule.

### Save and restore times and sizes

| model | file | tokens | size | save | restore warm | restore cold |
|---|---|---:|---:|---:|---:|---:|
| Qwen | zone1 | 2,518 | 180.8 MiB | 165 ms | 86 ms | — |
| Qwen | run | 7,925 | 569.0 MiB | 401 ms | 178 ms | 345 ms |
| gpt-oss | zone1 | 2,582 | 37.0 MiB | 29 ms | 11 ms | — |
| gpt-oss | run | 8,087 | 105.6 MiB | 74 ms | 27 ms | 142 ms |
| gpt-oss `--swa-full` | zone1 | 2,582 | 33.8 MiB | 26 ms | 11 ms | — |
| gpt-oss `--swa-full` | run | 8,040 | 101.8 MiB | 73 ms | 25 ms | 72 ms |

Times are the server's `save_ms` or `restore_ms`; the HTTP call adds under
3 ms. "Warm" means the file was still in the page cache from the save.
"Cold" means it was dropped first. The `--swa-full` cold restore (72 ms) was
probably still partly cached: there was no `fincore` on the host to check.
The non-`--swa-full` cold restore read 0.75 GB/s, and Qwen's read 1.7 GB/s.

**File sizes.**

- Qwen's file is its whole KV cache: 75,264 B per token, the same as §4.2's
  q8_0 K + f16 V arithmetic. At 16,384 tokens it would be about 1,176 MiB.
- gpt-oss's file holds the 12 full-attention layers in full
  (1,088 B × 12 per token) and only a window of the 12 sliding-window
  layers. With `--swa-full` that saved window was *smaller*, not larger:
  33.8 vs 37.0 MiB. So `--swa-full` buys nothing for restore and costs about
  210 MiB of RAM (LTRL-65).
- At 16,384 tokens a gpt-oss file would be about 210 MiB.

### What a restore saves

Re-reading the restored tokens from scratch costs the sum of the prefill
times that built them, all from the same runs:

| model | Zone 1 (~2.5k) prefill | ~8k-token run prefill | prompt speed, 2.5k → 8k |
|---|---:|---:|---|
| Qwen | 150 s | ~616 s (10.3 min) | 16.8 → 9.7 tok/s |
| gpt-oss | 140 s | ~473 s (7.9 min) | 18.4 → 14.7 tok/s |

A Zone 1 restore therefore replaces about 2.5 minutes of prefill with under
0.1 s. A pause-and-resume at 8k replaces about 8–10 minutes with under 1 s.

## Notes for the spec

1. **`--swa-full`: not needed** (§4.1, §4.3 fit probe, `model_profiles.swa_full`).
   - gpt-oss restores exactly with §4.1's flags, through a restart.
   - `swa_full` stays 0 for gpt-oss.
   - The onboarding check in §4.3 item 3 remains the place to decide it for
     other SWA models (gemma-4, not tested here).
2. **Making the Zone 1 file.** A prefill-only request with `n_predict: 1`
   leaves the slot at exactly the prompt: `n_saved` was 2,518 for a
   2,518-token prompt. The sampled token is not kept. So §5.1's
   `<run_id>_zone1.bin` can be saved straight after ORIENT builds Zone 1,
   with no extra turn.
3. **The closing delimiter is not in the file.** A run saved after a turn
   holds the reply but not the arena's closing delimiter (`<|im_end|>\n`,
   `<|end|>`). Those 1–2 tokens are evaluated after the restore. This is
   harmless. It is why `prompt_n` was 25 where `new_tokens` said 23.
4. **Memory while saving was not measured.**
   - A save writes the file through the page cache. For Qwen at full
     context that is about 1.15 GiB of dirty pages, while only about
     1.3–1.6 GiB is available (§4.2).
   - Dirty pages cannot be reclaimed until they are written back. A
     full-context save could briefly push `MemAvailable` toward
     `mem_crit_mib`.
   - LTRL-69 (Question 4, peak memory at full context) should include one
     full-context save. If it dips, LightRail could write with
     `sync_file_range`/`fdatasync` after each save, or rate-limit dirty
     pages for `llama/`.
5. **Chat preemption (§8.3).**
   - Pause plus resume costs under 1 s at 8k and about 1.5 s at 16k for
     Qwen; for gpt-oss, under 0.2 s and about 0.4 s.
   - NVMe space is not a concern: 309 GB free, and each paused run needs one
     file of at most ~1.2 GiB.
   - The chat itself starts with a cold cache. On gpt-oss it could not
     reuse even the shared start of the system prompt (`cache_n` 0),
     because the sliding-window cache had moved on.
   - Setting `preempt_background_for_chat = true` as an option is
     justified. The default can stay `false` until LTRL-69's memory check.
6. **A Question 3b finding.** In these runs gpt-oss sometimes headed its
   answer `<|channel|>final <|constrain|>…` or
   `<|channel|>commentary to=commentary <|constrain|>…` instead of
   `<|channel|>final<|message|>`. If that happens, the lazy grammar's
   trigger never fires. Recorded on LTRL-68.
