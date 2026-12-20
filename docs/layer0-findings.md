# Layer 0 findings and gate (LTRL-43)

Layer 0 (spec §13 item 0) ran on lenovo-llm from 2026-12-19 to 2026-12-20.
Setup:

- `llama-server` pinned at `e14727229`;
- CPU held at 15 W;
- `-c 16384 -t 8 -tb 8 --load-mode none`.

The full write-ups, with commands and logs, are in `spike/`. This page
gives each question's answer per model with its key numbers, then applies
the exit gate.

Models tested:

| model | role | cache settings |
|---|---|---|
| `Qwen3-Coder-30B-A3B` `UD-IQ3_XXS` | primary | flash attention off, `q8_0` K, `f16` V, `-ub 128` |
| `gpt-oss-20b` `mxfp4` (the Ollama copy) | escalation secondary | flash attention on, `q8_0` K and V, no `--swa-full` |
| `GLM-4.7-Flash` `UD-IQ3_XXS` | stand-in for the `<think>` row, Question 3b only | flash attention on, `q8_0` K and V |

## Gate verdict

**Both chosen models pass Questions 1, 2 and 3.** No model is dropped, and
§5 needed no redesign. Question 3 passes only with two fixes, both outside
§5 and both now in the spec (LTRL-256):

- untrusted text must go through `SafeTokenizer` (§4.1 item 4);
- gpt-oss needs a corrected think-cap profile (§4.4).

Questions 4 and 5 also pass for both models.

| question | Qwen3-Coder (primary) | gpt-oss (secondary) | GLM-4.7-Flash |
|---|---|---|---|
| 1. only new tokens evaluated; one-turn rewind | **pass** | **pass** | not run |
| 2. Zone 1 KV restore avoids re-prefill | **pass** | **pass**, without `--swa-full` | not run |
| 3a. injection, progress chunks, dropped tokens | **pass with `SafeTokenizer`**; `parse_special: false` alone fails | **pass with `SafeTokenizer`**; `parse_special: false` alone fails | not run |
| 3b. think-cap in one request | not applicable: it does not think, so the grammar runs from token 0 | **pass with the corrected profile**; the original §4.4 profile armed 5 of 10 | **fails in one request**: it never opens `<think>`; passes with the client-side two-request budget |
| 4. peak memory at full context with a 768 MiB sandbox | **pass**, 89 MiB of slack | **pass**, about 300 MiB of slack | not run |
| 5. speed per speculative mode, under grammar and budget | **pass**: stable; `none` is fastest | **pass**: stable; `ngram-mod` 8/16 is 6% faster | not run |

What survives:

- **Qwen3-Coder** stays the primary and **gpt-oss** the escalation secondary.
  Each still has to pass onboarding (§4.3) in Layer 1 before it takes its
  role.
- Whether gpt-oss may use more memory than the budget (LTRL-233) is still the
  user's decision. Question 4 shows it fits under llama-server without
  needing more.
- **GLM-4.7-Flash** stays an onboarding candidate. Its profile needs
  `client_budget = 1` (§4.4) and, with flash attention off, `f16` K and V
  (§4.1 item 1).
- **The other staged models** were only load-checked (LTRL-64). Onboarding
  decides them (LTRL-97):
  - `DeepSeek-Coder-V2-Lite` is the fallback primary.
  - `Devstral-Small-2-24B` generates at 1.6 tok/s on an empty context and is
    unlikely to be useful.
  - `Ling-Coder-lite` is evaluation-only, because its trained context is
    4,096 tokens.

## 1. Does each turn evaluate only its new tokens? (`spike/q1_reuse.md`, LTRL-65)

The test was ten grammar-constrained token-ID turns, plus one turn cut off
at `n_predict` 800 and then rewound.

| | Qwen3-Coder | gpt-oss |
|---|---:|---:|
| normal turns where `prompt_n` = appended tokens exactly | 11/11 | 11/11 |
| extra tokens on a normal turn (allowed: 32) | 0 | 0 |
| rewind `prompt_n` (notice only: 18 Qwen, 20 gpt-oss) | **18** | **25**, with `--ctx-checkpoints 2` |
| rewind without checkpoints | — | 543: the whole prompt was re-read |
| rewind with `--swa-full` instead of checkpoints | — | 19, but costs about 210 MiB |

`prompt_n` is always `len(new_tokens)` minus the previous reply's length,
because the server already holds the reply. LTRL-245's long run had already
confirmed reuse for Qwen up to 14,278 tokens. gpt-oss kept reusing past the
point where its 128-token sliding window starts evicting (about 770 tokens).

## 2. Does restoring the Zone 1 KV file avoid re-prefill? (`spike/q2_restore.md`, LTRL-66)

After every restore, the next request evaluated exactly
`len(prompt) − n_restored` tokens.

| | Qwen3-Coder | gpt-oss | gpt-oss with `--swa-full` |
|---|---:|---:|---:|
| Zone 1 restore: `prompt_n` / expected | 131 / 131 | 129 / 129 | 129 / 129 |
| run restored after a chat took the slot | 28 / 28 | 25 / 25 | 25 / 25 |
| cold restore after a server restart | 25 / 25 | 22 / 22 | 22 / 22 |
| file per 1k tokens | 71.8 MiB | 13.1 MiB | (smaller window) |
| 8k-token restore, warm / cold | 178 / 345 ms | 27 / 142 ms | 25 / 72 ms |
| re-reading the same 8k tokens | about 10.3 min | about 7.9 min | |

`--swa-full` buys nothing for restore. The Zone 1 file can be saved after a
prefill-only request with `n_predict: 1` (`n_saved` 2,518 for a 2,518-token
prompt). A file saved after a turn lacks the closing delimiter, so 1–2
tokens are re-read after a restore.

## 3a. Are token arrays exact and safe from injection? (`spike/q3_tokens.md`, LTRL-67)

| | Qwen3-Coder | gpt-oss |
|---|---|---|
| special tokens (from the GGUF) | 293 | 1,090 |
| leak with `parse_special: false` | **6** (`<think>`, `</think>`, the tool tags) | **1,074** (`<\|start\|>`, `<\|channel\|>`, `<\|message\|>`, `<\|end\|>`, `<\|constrain\|>` and 1,069 reserved) |
| leak through `SafeTokenizer` | 0 | 0 |
| progress chunks | carry `tokens: [0]`; filtered by `prompt_progress` | same |
| dropped-token gaps in 8 emoji and CJK turns | 14, all repaired exactly | 48, all repaired exactly |

The cause is in llama.cpp: it matches user-defined tokens inside plain text
whatever `parse_special` says, and at load it re-marks five Harmony control
tokens as user-defined. `SafeTokenizer` cuts every occurrence of a
special-token string and tokenizes the pieces separately. Each cut costs
1–4 tokens.

## 3b. Does the think-cap work in one request? (`spike/q3_thinkcap.md`, LTRL-68)

| check | gpt-oss, original §4.4 profile | gpt-oss, `gpt-oss-constrain` | GLM-4.7-Flash |
|---|---:|---:|---:|
| forced budget ends at the cap and the grammar runs | 6/6 (exactly 24 thinking tokens) | 3/3 | 0/12: the budget never arms |
| lazy grammar arms on the natural answer | 5/10 | 30/30 probes, 30/30 conversation turns | 0/5 |
| extra `<\|end\|>` end tag breaks forcing (the spec's rule) | 0/2 armed, as the spec predicts | — | — |
| guard retry with the start tag prefilled | arms nothing (ran 174 and 285 tokens) | — | arms nothing (549 tokens) |
| guard retry as zero-think | 2/2 | — | 2/2 |
| client-side two-request budget | — | — | 5/5; phase 2 `prompt_n` 1–14 |
| unarmed guard: `{` check / start tag or trigger check | 4 of 18 caught / 18 of 18 caught, 1 false positive in 33 | | |

The pinned sampler explains this. A lazy grammar is ignored while the budget
counts, and the budget ends only on an end tag. So every trigger must also
end the budget. Without the `preserved_tokens` field, a special-token
trigger gets HTTP 400.

## 4. Peak memory at full context (`spike/q4_memory.md`, LTRL-69)

| | Qwen3-Coder | gpt-oss | budget |
|---|---:|---:|---:|
| `llama-server` peak RSS | 13,793 MiB | 13,609 MiB | ≤ 13,845 |
| MemAvailable, full context | 1,325 | 1,520 | 1,172 + 128 for the daemon |
| with the helper holding 768 MiB | 550 | 741 | 404 + 128 |
| lowest: helper plus a full-context slot save | 517 | 726 | ≥ 300 + 128 |
| swap, `pgmajfault` growth, OOM events | 0 / 3 at load / 0 | 0 / 0 / 0 | 0 |
| slot file at full context | 1,160 MiB, saved in 0.7 s | 207 MiB, 0.12 s | |

With the daemon's 128 MiB, Qwen's worst case is about 389 MiB, 89 MiB above
the kill threshold. Any of these would use up that slack, so the reserve
stays as it is:

- `-ub` above 128;
- `--swa-full`;
- a daemon above 128 MiB;
- a second sandbox.

`llama/memory.current` also counts about 1.2 GiB of clean GGUF page cache.
Judge the model by `memory.stat` `anon` or VmRSS instead.

## 5. Heat-soaked speed per speculative mode (`spike/q5_speed.md`, LTRL-70)

Generation tok/s, summed over three edit actions under the edit grammar.
gpt-oss also had ACT's think budget.

| mode | Qwen3-Coder | gpt-oss |
|---|---:|---:|
| `none` | **5.32** | 5.74 |
| `ngram-cache` | 3.31 | 4.75 |
| `ngram-simple` | 4.83 | 5.34 |
| `ngram-mod` (48–64) | 4.57 | 5.37 |
| `ngram-mod` 8/16 | 5.13 | **6.09** |
| prompt tok/s, every mode | 16.8 | 17.9 |

All 30 actions parsed, and forced budget turns stayed valid with speculation
on. The CPU fell from about 3.0 GHz to about 2.15 GHz under load.

## The load check (`spike/load_check.md`, LTRL-64)

Every staged file loads on the pinned build at 16,384 context. The figures
below are for one 64-token reply on an empty context at `-ub 512`, not
heat-soaked, so they are not budget rates.

| model | flash attention on: available / gen tok/s | flash attention off: available / gen tok/s |
|---|---:|---:|
| Qwen3-Coder `UD-IQ3_XXS` | 1,928 MiB / 8.5 | 1,589 MiB / 8.0 |
| gpt-oss | 1,610 / 7.3 | 1,495 / 6.8 |
| DeepSeek-Coder-V2-Lite | 2,913 / 15.9 | 2,119 / 15.2 |
| gemma-4-26B | 1,666 / 5.4 | 1,389 / 5.3 |
| GLM-4.7-Flash `UD-Q3_K_XL` | 1,400 / 11.4 | `f16` K and V only: 1,011 / 9.6 |
| GLM-4.7-Flash `UD-IQ3_XXS` | 2,183 / 6.2 | `f16` K and V only: 1,819 / 6.7 |
| Devstral-Small-2-24B | 1,510 / 1.6 | 887 / 1.6 |
| Ling-Coder-lite (capped at 4,096) | 3,886 / 15.5 | 3,629 / 14.9 |

Other findings:

- MLA models cannot mix K and V cache types.
- The Ollama copy of gpt-oss has no chat template. LightRail renders Harmony
  itself, so this does not matter to it.

## Spec changes

LTRL-256 applied every finding above to `LIGHTRAIL_SPEC.md`: §4.1, §4.2,
§4.3, §4.4 (rewritten), §5.1, §8.3, §9.4, §10 and §13. The watchdog limits
in §4.2 and §9.4 were confirmed and left as they were.

This gate added the load-check results that had not yet reached the spec:

- §4.1 item 1: MLA models need `f16` for both K and V.
- §4.2: measured speeds replace the `gemma-4`, `GLM-4.7-Flash`, `Devstral`
  and draft estimates, with a loaded-memory figure for each. The heat-soaked
  Question 5 rates were added for both chosen models.
- §4.2: the gpt-oss file has no chat template.
- §4.3 item 4: the worked budget estimate was redone with the primary's
  rates at depth.

## Open after the gate

- **LTRL-260 (decided):** at the primary's rates at depth, 40 turns take
  about 128 minutes before any test runs (the gate's first hand estimate
  said 134), so the old 7,200 s default did not fit. The user chose to
  derive each profile's default from its rates, with a floor of 10,800 s
  (§4.3 item 4, `internal/tuner/budget.go`).
- **LTRL-233 (user decision):** the secondary's memory allowance.
- **Not measured in Layer 0:**
  - quality at the primary's exact settings (flash attention off, `f16` V);
  - long-context speed for the models other than the two chosen ones;
  - GLM at full context.

  Onboarding and `lr model eval` cover these.
