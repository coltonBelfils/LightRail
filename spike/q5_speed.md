# Question 5: heat-soaked speed per speculative mode (LTRL-70)

Spec §13 item 0.5, §4.1 item 3, §4.3 step 2.
Run on lenovo-llm, 2026-12-19, pinned llama.cpp e14727229, 15 W,
`-c 16384 -t 8 -tb 8`, `--load-mode none`.

**Every mode was stable with the grammar and the reasoning budget
active.** All 30 requests ended normally (`eos`) and produced an edit
action that parses. No mode crashed or logged a warning, and the server
never turned speculation off. **But on this host, speculation pays only
for gpt-oss, and only with short drafts.**

Generation and prompt speed are summed over the three tasks (tokens ÷
time):

| mode | Qwen3-Coder gen tok/s | vs none | gpt-oss gen tok/s | vs none | Qwen drafts accepted | gpt-oss drafts accepted |
|---|---:|---:|---:|---:|---:|---:|
| `none` | **5.32** | — | 5.74 | — | — | — |
| `ngram-cache` | 3.31 | **−38%** | 4.75 | −17% | 398 / 1,086 | 628 / 1,880 |
| `ngram-simple` | 4.83 | −9% | 5.34 | −7% | 167 / 447 | 335 / 901 |
| `ngram-mod` (draft 48–64, default) | 4.57 | −14% | 5.37 | −6% | 87 / 448 | 221 / 768 |
| `ngram-mod` (draft 8–16) | 5.13 | −4% | **6.09** | **+6%** | 85 / 160 | 203 / 288 |
| prompt tok/s, all modes | 16.8 | | 17.9 | | | |

Recommendations:

- **Qwen3-Coder (primary): `--spec-type none`.**
- **gpt-oss (escalation): `--spec-type ngram-mod --spec-ngram-mod-n-min 8
  --spec-ngram-mod-n-max 16`.** Its +6% comes almost entirely from the
  copy-heavy task, and there is one sample per cell. Let `lr model tune`
  confirm it, or keep `none`.

## How it was run

`-speed` (`spike/harness/speed.go`):

- **Per mode:** restart `llama-server` with that mode.
- **Warm-up:** keep the model generating free text for 5 minutes before
  the first mode, and for 60 s after each later restart.
- **Timed requests:** each task in `speedTasks` runs once, as a fresh
  one-turn conversation:
  - Grammar: an edit action (`{"action": "edit", "path", "old_block",
    "new_block"}`, unbounded JSON strings).
  - For gpt-oss: the reasoning-budget fields at ACT's 250 tokens, and
    Question 3b's recommended `gpt-oss-constrain` header and triggers.
  - `n_predict`: 1,024 action tokens (plus the budget for gpt-oss).
  - `seed`: 42.
- **Heat:** a sampler logs the mean CPU clock and the package temperature
  every second to `.heat.jsonl`.

```sh
go run ./spike/harness -model qwen3-coder -out ~/spike/logs/q5 -speed -action 1024
go run ./spike/harness -model gpt-oss-constrain -out ~/spike/logs/q5 -speed -action 1024
```

| task | file | asks for | how much of the output copies the prompt |
|---|---|---|---|
| `rename` | `internal/store/sqlite.go` | rename two parameters of `pool`; old and new block are the whole function | almost all of it |
| `add-method` | same file (so its prefill mostly hits the cache) | a `Ping` method after `Close`; old block is `Close` | about half |
| `new-test` | `internal/tuner/fit.go` | a new `pad_test.go`; empty old block | almost none |

**The runs were heat-soaked.** At the start of each warm-up the CPU ran at
2.8–3.0 GHz. During the timed requests it averaged 2,152 MHz (Qwen) and
2,117 MHz (gpt-oss), at 73–81 °C. The per-request means stayed within
2,075–2,194 MHz, so no mode had a heat advantage.

## Results per task

Generation tok/s. The drafts column is accepted / drafted.

| mode | Qwen rename | add-method | new-test | gpt-oss rename | add-method | new-test |
|---|---:|---:|---:|---:|---:|---:|
| none | 5.47 | 5.45 | 5.04 | 5.78 | 5.84 | 5.50 |
| ngram-cache | 3.71 (224/501) | 3.76 (89/200) | 2.67 (85/385) | 5.84 (405/871) | 4.64 (166/561) | 3.25 (57/448) |
| ngram-simple | 4.72 (145/384) | 5.37 (20/37) | 4.70 (2/26) | 5.54 (296/672) | 5.00 (39/229) | 5.49 (0/0) |
| ngram-mod | 4.50 (77/320) | 4.11 (10/128) | 5.05 (0/0) | 5.50 (201/576) | 5.14 (20/192) | 5.48 (0/0) |
| ngram-mod 8–16 | 5.22 (74/128) | 5.07 (11/32) | 5.06 (0/0) | **6.51** (189/256) | 5.83 (14/32) | 5.52 (0/0) |

What the per-task results show:

- **Drafts that miss cost time.** `ngram-cache` drafts the most and
  accepts the least. It was the slowest mode on every task except gpt-oss
  `rename`, down to half of `none`'s speed on new code.
- **Short drafts waste less.** With drafts of 8–16 tokens instead of
  48–64, `ngram-mod` drafted far less and accepted 53% (Qwen) and 70%
  (gpt-oss) of what it drafted, against 19% and 29% with the defaults.
- **Copying is where speculation can win.**
  - gpt-oss `rename` with short drafts accepted 74% and ran 13% faster.
  - On `new-test`, the modes based on `ngram-mod` drafted nothing and
    matched `none`.
- **Qwen gains nothing even when its drafts are accepted.** Short-draft
  `rename` accepted 58% and was still 5% slower than `none`. The likely
  reason: verifying a batch of drafted tokens is expensive on Qwen. It
  routes each token to 8 of 128 experts, so a batch touches many more
  expert weights than one token does. And with flash attention off, each
  verification step also costs more attention time. gpt-oss routes to 4
  of 32 experts, so verification costs less. This explanation was not
  measured directly.
- **Escaping limits what can be copied.** Inside the action's JSON
  strings, code is escaped: newlines become `\n`, tabs `\t`, quotes `\"`.
  So the output's tokens match the prompt's raw code only within lines.
  This probably explains why the comment on this task saw +9.6% for Qwen
  with short drafts on free-text Go refactoring, but here, under the
  action grammar, it was −4%. That too is an explanation, not a
  measurement.
- **Prompt speed does not depend on the mode.** It stayed at 16.8 and
  17.9 tok/s in every mode. The `add-method` request shares its file with
  `rename`, so it re-read only 66 (Qwen) and 539 (gpt-oss) tokens. Its
  lower prompt tok/s is a short-batch effect.

## Correctness under speculation

- **Grammar:** all 30 actions parse as the edit object.
- **`old_block` matching:** 29 occur exactly once in the file, or are
  empty for the new file. The exception is gpt-oss `add-method` with
  `ngram-cache`, whose `old_block` does not match the file. That is a
  model mistake under sampling, not a grammar failure.
- **Same output across modes:** Qwen's outputs had the same length in
  every mode (344, 145–149 and 226–231 tokens). With the fixed seed,
  speculation left its sampling almost unchanged. gpt-oss's lengths varied
  more (599–607, 335–425 tokens).
- **Reasoning budget:** gpt-oss `rename` ran out of its 250-token budget
  in every mode, and was forced into the answer header. Two `add-method`
  turns were forced too. Forcing worked with speculation on: every forced
  turn still produced a valid action.

The harness's first scoring parsed from the first `{` in the output. For
gpt-oss that is often in the analysis text, which quotes code. So the live
log shows `grammar false` for ten gpt-oss turns (`rename` and `add-method`
in every mode). `-rescore` re-checks from
the last answer header (`checkEdit`, tested in `speed_test.go`). The
corrected results are in `*.rescore.txt`, and the tables above use them.

## What this means for the spec

1. **§4.1 item 3 holds as written.** Speculation stays off unless
   autotune shows a mode to be stable and faster under the grammar and
   budget. Every mode was stable, but only one was faster, on one model.
2. **§4.3 step 2's candidate list should include `ngram-mod` with short
   drafts.**
   - Add the `--spec-ngram-mod-n-min` / `--spec-ngram-mod-n-max` pair, at
     least 8/16 next to the 48/64 default.
   - `ngram-cache` was never faster and can be dropped from the default
     search.
   - Record the draft flags with the mode in the profile:
     `speculative_mode` alone cannot express 8/16.
3. **§4.3 step 2's workload needs care.**
   - Gains depend on how much of the output copies the prompt: +13% on
     `rename`, 0% on `new-test`. Time a copy-heavy edit and a new-code
     edit, and weight them as agent turns are.
   - One run per cell cannot separate a few percent from noise. Repeat
     each cell, and enable a mode only past a margin, for example ≥ 5% on
     the weighted mean.
   - A fixed 256-token generation is shorter than these turns (145–607
     tokens).
4. **Expected profiles on this host:** Qwen3-Coder `none`; gpt-oss
   `ngram-mod` 8/16, if autotune confirms it.
5. **Heat-soak is needed, as the spec says.** The clock fell from about
   3.0 GHz to about 2.15 GHz under load.

## Files

- `spike/harness/speed.go`: `-speed` and `-rescore`, the edit grammar, the
  tasks and the heat sampler. `speed_test.go` covers `checkEdit` (also
  after thinking), the grammar roots and mode parsing.
- `server.go`: `ServerOptions.Spec`. `client.go` and `session.go` now
  record `draft_n` and `draft_n_accepted`.
- Logs: `spike/logs/q5/`.
  - `*.speed.jsonl`: one line per request, with the text.
  - `*.heat.jsonl.gz`: clock and temperature every second.
  - `*.server.log`: one per mode.
  - `qwen.txt`, `oss.txt`: console output.
  - `*.rescore.txt`: the corrected scoring.
  - Chunk logs stay on lenovo-llm in `~/spike/logs/q5/`.
