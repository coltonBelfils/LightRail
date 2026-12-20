# Question 1: does each turn evaluate only its new tokens? (LTRL-65)

Spec §13 item 0.1, §5.1, §4.4 ("Truncation vs. Append-Only KV").
Run on lenovo-llm, 2026-12-19, pinned llama.cpp e14727229, CPU at 15 W.

**Answer: yes, for both models.**

- **Reuse:** on every normal turn, `timings.prompt_n` was *exactly* the
  number of tokens appended since the server's cache ended. That count is
  the user message and delimiters; the previous reply is already cached. So
  every turn cost 0 extra tokens, well inside the `+32` allowance. This
  includes gpt-oss with its 128-token sliding window, past the point where
  the window cache starts evicting (from ~770 tokens).
- **Single-turn rewind:** after a turn cut off at `n_predict` 800, resending
  the pre-turn prompt plus the truncation notice re-read only the notice:
  - Qwen: 18 tokens.
  - gpt-oss with `--ctx-checkpoints 2`: 25 tokens.
  - gpt-oss without checkpoints: the whole 543-token prompt.
  - gpt-oss with `--swa-full` instead of checkpoints: 19 tokens, but
    `--swa-full` costs ~210 MiB.

  §4.1's `--ctx-checkpoints 2` and no `--swa-full` are right for rewinds.
  Question 2 (LTRL-66) decides `--swa-full` for KV restore separately.

## How it was run

`spike/harness` (this branch adds `-rewind-at`, `-rewind-predict` and
`-ctx-checkpoints`). There are ten grammar-constrained token-ID turns.
Before turn 6, `-rewind-at 6` adds a free-text turn asking for a long code
listing, cut off at `-rewind-predict 800` tokens. It then rewinds:

1. It drops the cut-off output, keeping the pre-turn prompt unchanged.
2. It appends `[Previous action truncated at n_predict; emit a smaller
   edit.]`, closed as a finished assistant message (Qwen: notice +
   `<|im_end|>\n<|im_start|>assistant\n`; gpt-oss:
   `<|channel|>commentary<|message|>` notice `<|end|><|start|>assistant`).
3. It generates again.

So each run has 12 requests: 10 turns, the cut-off turn and the retry.

```sh
go run ./spike/harness -model qwen3-coder -out ~/spike/logs/q1 -rewind-at 6
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q1 -rewind-at 6
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q1 -rewind-at 6 -ctx-checkpoints 0
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q1 -rewind-at 6 -ctx-checkpoints 0 -server-arg=--swa-full
```

Qwen ran with its profile's settings: flash attention off, `q8_0` K, `f16`
V, `-ub 128`. gpt-oss ran with §4.1's: flash attention on, `q8_0`/`q8_0`.
The turn logs are in `spike/logs/q1/`.

## Results

`new` is the number of tokens appended since the last request, including the
model's previous reply (`new_tokens` in the log). `reply` is the previous
turn's generated tokens, which the server already holds. Request 7 is the
rewind.

### Qwen3-Coder-30B UD-IQ3_XXS (`qwen3-coder-20261219T183437`)

| req | prompt | new | reply | new − reply | prompt_n | cache_n | gen | stop |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 68 | 68 | 0 | 68 | 68 | 0 | 15 | eos |
| 2 | 101 | 33 | 15 | 18 | 18 | 83 | 17 | eos |
| 3 | 159 | 58 | 17 | 41 | 41 | 118 | 48 | eos |
| 4 | 230 | 71 | 48 | 23 | 23 | 207 | 18 | eos |
| 5 | 276 | 46 | 18 | 28 | 28 | 248 | 26 | eos |
| 6 | 332 | 56 | 26 | 30 | 30 | 302 | **800** | **limit** |
| **7 rewind** | 350 | 18 | — | 18 | **18** | 332 | 412 | eos |
| 8 | 802 | 452 | 412 | 40 | 40 | 762 | 32 | eos |
| 9 | 859 | 57 | 32 | 25 | 25 | 834 | 26 | eos |
| 10 | 906 | 47 | 26 | 21 | 21 | 885 | 32 | eos |
| 11 | 969 | 63 | 32 | 31 | 31 | 938 | 36 | eos |
| 12 | 1024 | 55 | 36 | 19 | 19 | 1005 | 47 | eos |

In this run the long request was the earlier text: "List every prime
number below 5000". A rerun with the Go-constants request (`19T190733`)
made Qwen shorten its answer to 106 tokens, so nothing was cut off. Its
rewind still read only the notice (18). Qwen has no sliding window, so the
request text does not change the result.

LTRL-245's long-context run had already checked Qwen with the same settings
up to 14,278 tokens: `reuse_ok` held on every turn.

### gpt-oss-20b, `--ctx-checkpoints 2` (§4.1) (`gpt-oss-20261219T184335`)

| req | prompt | new | reply | new − reply | prompt_n | cache_n | gen | stop |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 117 | 117 | 0 | 117 | 117 | 0 | 25 | eos |
| 2 | 157 | 40 | 25 | 15 | 15 | 142 | 30 | eos |
| 3 | 221 | 64 | 30 | 34 | 34 | 187 | 83 | eos |
| 4 | 324 | 103 | 83 | 20 | 20 | 304 | 27 | eos |
| 5 | 376 | 52 | 27 | 25 | 25 | 351 | 71 | eos |
| 6 | 490 | 114 | 71 | 43 | 43 | 447 | **800** | **limit** |
| **7 rewind** | 510 | 20 | — | 20 | **25** | 485 | 337 | eos |
| 8 | 884 | 374 | 337 | 37 | 37 | 847 | 38 | eos |
| 9 | 944 | 60 | 38 | 22 | 22 | 922 | 56 | eos |
| 10 | 1018 | 74 | 56 | 18 | 18 | 1000 | 56 | eos |
| 11 | 1100 | 82 | 56 | 26 | 26 | 1074 | 55 | eos |
| 12 | 1171 | 71 | 55 | 16 | 16 | 1155 | 49 | eos |

The rewind resumed from the checkpoint at 485 of the 490 pre-turn tokens,
so it re-read the 5 tokens after it plus the 20-token notice. At the pin,
the server takes two checkpoints per request:

- one where the cached prefix ends;
- one 4 tokens before the end of the prompt.

Both are logged as `erasing old context checkpoint (… n_tokens = …)`.
`--ctx-checkpoints 2` therefore keeps exactly the latest request's pair.
That is enough for a one-turn rewind and no deeper, which matches §4.4.
Each checkpoint was 1.6 MiB.

### gpt-oss controls: request 7 (the rewind) only

| run | prompt | new | prompt_n | cache_n | result |
|---|---:|---:|---:|---:|---|
| `--ctx-checkpoints 0` (`185550`) | 543 | 20 | **543** | 0 | rewind miss: whole prompt re-read |
| `--ctx-checkpoints 0 --swa-full` (`190131`) | 526 | 20 | **19** | 507 | rewind works, no checkpoint needed |

In both control runs, every other turn read exactly its new tokens, as in
the table above.

The miss is what §4.4 predicts. At 800 tokens the cut-off output is longer
than the window cache: with `-ub 512` that cache holds about 768 cells.
That pushed the cache's oldest position past the rewind point minus the
window. A cut-off shorter than ~640 tokens would not have shown the miss.
Every agent-phase `n_predict` is at least 512 plus thinking (§4.4), so real
truncations are about this long.

### Memory cost of `--swa-full` (gpt-oss, idle after load, 16,384 ctx)

| flags | MemAvailable | server RSS |
|---|---:|---:|
| §4.1 (`--ctx-checkpoints 2`) | 1,659 MiB | 13,479 MiB |
| plus `--swa-full` | 1,442 MiB | 13,683 MiB |

`--swa-full` costs about 205–217 MiB, as the KV arithmetic predicts: 12
sliding-window layers × 16,384 cells × 1,088 B ≈ 204 MiB. Two checkpoints
cost about 3.2 MiB.

## Notes for the spec

1. **§5.1 acceptance test.** The test holds with a 0-token margin. Measured
   against `new_tokens` as §5.1 defines it (appended IDs, previous output
   included), `prompt_n` is always *smaller*, because the server already
   holds the reply it generated. A tighter check is possible: `prompt_n ==
   new_tokens − len(previous output)`. It would catch a drifted reply
   (`token_gap`) more precisely, but the `+32` rule as written is never
   breached by correct reuse. No change is needed.
2. **§4.4 rewind notice framing.** §4.4 says "pre-turn prompt plus a short
   notice". The pre-turn prompt already ends with the assistant header, so
   the notice lands inside an assistant message. This spike closed that
   message and opened a fresh assistant turn. Layer 4's arena should do the
   same, and §4.4 could say so. For gpt-oss, a `commentary` message works;
   both models carried on normally after it.
3. **Rewind cost on gpt-oss.** 25 tokens versus 18–19 elsewhere: the 5
   extra tokens are the gap between the checkpoint and the end of the
   prompt. This is negligible. §4.4's "a checkpoint 4 tokens before the end
   of each prompt" matches the pin.
4. **gpt-oss refused a request.** It turned down the first long request
   ("I'm sorry, but I can't provide that list here" for a list of primes),
   and once wrote a tool-call-shaped `commentary to=…` header in free-text
   mode. Neither affects KV reuse. Both are notes for Question 3b (LTRL-68)
   and the gpt-oss profile.
