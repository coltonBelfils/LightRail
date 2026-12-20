# Question 3b: does the think-cap work in one request? (LTRL-68)

Spec §13 item 0.3 (second half), §4.4.
Run on lenovo-llm, 2026-12-19, pinned llama.cpp e14727229, 15 W.

Models:

- gpt-oss-20b (Harmony). This is the escalation model.
- GLM-4.7-Flash UD-IQ3_XXS, standing in for the `<think>` row.

Qwen3-Coder, the primary model, does not think. It uses the
"Non-thinking" row of §4.4: grammar from token 0 and no budget. The
think-cap only matters for gpt-oss and any later `<think>` model.

| check | gpt-oss, §4.4 profile | gpt-oss, `gpt-oss-constrain` profile | GLM-4.7-Flash, §4.4 `<think>` row |
|---|---|---|---|
| a forced budget ends thinking at the cap and the grammar runs | **yes**: 6/6, exactly 24 thinking tokens | **yes**: 3/3 | **no**: the model never opens `<think>`, so the budget never arms (0/12 turns) |
| the lazy grammar arms on the model's natural answer | **no**: 5/10 | **yes**: 30/30 probes, 30/30 conversation turns | **no**: 0/5 |
| an extra `<|end|>` end tag breaks forcing (the end-tag rule) | **yes**, as the spec says: 0/2 armed | (the same rule) | — |
| `preserved_tokens` is required for a special-token trigger | — | — | **yes**: HTTP 400 without it |
| guard retry: "prefill the start tag" arms the budget | **no**: ran 174 and 285 tokens with no cap and no grammar | — | **no**: 549 tokens, stopped at `n_predict` |
| guard retry: zero-think (`MaxThinkTokens = 0`) | **yes**: 2/2 | — | **yes**: 2/2 |
| client-side two-request budget | — | — | **yes**: 5/5, phase-2 `prompt_n` 1–14 |

**Each probe checks whether the grammar was active.** The canary grammar
(`canaryGBNF` in `spike/harness/thinkcap.go`) allows only
`{"grammar": "on", "text": …}`. The system prompt asks for
`{"action": "reply", …}`. So output with a `"grammar"` key was generated
under the grammar. Output with an `"action"` key was not.

```sh
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q3b -thinkcap
go run ./spike/harness -model gpt-oss-dual -out ~/spike/logs/q3b -thinkcap
go run ./spike/harness -model gpt-oss-constrain -out ~/spike/logs/q3b -thinkcap
go run ./spike/harness -model glm -out ~/spike/logs/q3b -thinkcap
go run ./spike/harness -model gpt-oss-constrain -out ~/spike/logs/q3b -safe     # ×3, 10 turns each
go run ./spike/harness -model gpt-oss -out ~/spike/logs/q3b -thinkcap -probe skip-analysis-forced
```

## What the pinned sampler does

These facts come from reading `common/reasoning-budget.cpp` and
`common/sampling.cpp` at the pin. The probes below confirm each one.

1. **The budget starts counting only when the model generates the start tag
   itself.** It counts generated tokens and the chat template's
   `generation_prompt`. A `/completion` request cannot set
   `generation_prompt`. So a start tag prefilled in the prompt never arms
   the budget.
2. **A lazy grammar is ignored while the budget is counting.** The grammar
   applies only when the budget is idle (never armed) or done. While it is
   counting, the grammar does not even see triggers.
3. **The budget ends only on an end-tag match or at the cap.** If the model
   leaves analysis by a header that is not an end tag, the budget keeps
   counting through the answer. The grammar is then ignored, even when the
   header contains a trigger.
4. **Any end-tag match also ends forcing**, as §4.4's first rule says.

Points 2 and 3 matter most. **Every way into the answer must be an end
tag as well as a trigger.** A trigger alone only covers the case where the
model skips analysis entirely.

## gpt-oss: the §4.4 profile misses half the answers

The forced budget works exactly. With a cap of 24, every `forced-budget`
probe counted exactly 24 thinking tokens. The sampler then forced
`\n[Budget reached: …]<|end|><|start|>assistant<|channel|>final<|message|>`,
and the canary grammar ran (6/6, including 3 with `<|constrain|>`
banned).

Without forcing, the model often writes its own answer header in a
different form:

```text
<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>
   ids: … 200005 17196 220 200003 4108 200008
```

A variant drops `json<|message|>` and puts the `{` straight after
`<|constrain|>`. Neither form matches the end tag or the trigger. The
budget keeps counting, and the answer is not under the grammar.

| probe (gpt-oss, §4.4 profile) | grammar armed |
|---|---:|
| `natural-1..10`: each default user turn, alone | 5/10 |
| the same with `<|constrain|>` banned by `logit_bias` | 3/10 |
| `skip-analysis` (system: "do not use analysis") | 1/4 |
| `unarmed-commentary` (system: "plan in commentary first") | 1/3 |

**Banning `<|constrain|>` makes it worse.** The model then writes headers
such as `final 0x…`, `commentary to=assistant code` and `final <|message|>`.

**The model never skipped analysis.** It opened analysis in every probe,
including the ones where the system prompt told it not to. When analysis
was banned outright (`skip-analysis-forced`, analysis token banned), it
answered in the commentary channel:
`<|channel|>commentary to=assistant code<|message|>{"action": …`. That
missed the grammar 3/3.

### The fix: `<|constrain|>` as an end tag and a trigger

`gpt-oss-constrain` (`spike/harness/session.go`):

| field | value |
|---|---|
| `reasoning_budget_end_tags` | `["<|end|><|start|>assistant<|channel|>final<|message|>", "<|constrain|>"]` |
| `grammar_triggers` | `<|channel|>final<|message|>`, `<|constrain|>` (both `WORD`) |
| `preserved_tokens` | `<|start|>`, `<|end|>`, `<|channel|>`, `<|message|>`, `<|constrain|>` |
| GBNF `root` | `("<|channel|>final<|message|>" \| "<|constrain|>" ctype?) ws action`, with `ctype ::= [a-zA-Z]{1,8} "<|message|>"` |

`<|constrain|>` is not part of the forced sequence, so it cannot end forcing
early. `checkEndTags` accepts the profile. It still rejects an added
`<|end|>`, which ends at token 13 of the 18-token forced sequence.

With `ctype?`, the grammar accepts all three observed forms:

- `<|constrain|>json<|message|>{`
- `<|constrain|>{`
- a longer header such as `<|constrain|>response_id=1 …`. Here the grammar
  forces it into `<|constrain|>response<|message|>`, which was seen in
  `skip-analysis-forced`.

| probe | §4.4 profile | `gpt-oss-dual` | `gpt-oss-constrain` |
|---|---:|---:|---:|
| `forced-budget` | 3/3 | 3/3 | 3/3 |
| `skip-analysis` | 1/4 | 4/4 | 4/4 |
| `unarmed-commentary` | 1/3 | 3/3 | 3/3 |
| `natural-1..20` | 5/10 | 20/20 | 20/20 |
| `skip-analysis-forced` (analysis banned) | 0/3 | — | 2/3 |
| 10-turn `-safe` conversations | — | 16/20 turns had a header it catches | 30/30 turns had a header it catches |

`gpt-oss-dual` was the first attempt. Its second end tag and trigger were
the full `…final <|constrain|>` header. In one of its two conversations,
four turns answered with
`<|channel|>commentary to=assistant <|constrain|>json<|message|>`, which it
misses. A bare `<|constrain|>` catches every header seen in any run. In
the three `gpt-oss-constrain` conversations, all 30 turns happened to use
`final<|message|>`.

The one remaining miss is `skip-analysis-forced`. With analysis banned,
the model answered in the commentary channel with no `<|constrain|>`. That
happens only when analysis is banned, which LightRail never does. The
corrected guard below catches it.

## The unarmed guard

§4.4 aborts a turn if the model emits neither the start tag nor `{` within
16 tokens. **The `{` check is wrong.** A `{` in an unconstrained answer, or
in a code block, satisfies it. Examples:

- the commentary-channel answers in `skip-analysis-forced`;
- GLM's `` ```json\n{ `` answers.

The spec guard caught only 4 of 18 unarmed turns:

- 1 of 3 in `skip-analysis-forced` with the §4.4 profile;
- 0 of 1 with `gpt-oss-constrain`;
- 1 of 12 on GLM;
- both `prefilled-start-tag` turns on gpt-oss. Their text has no `{` early.

The corrected guard checks whether, within 16 tokens, the model has
emitted **the start tag or any trigger** (`unarmed` in `thinkcap.go`). It
flagged all 18. The guard applies only to lazy requests: a zero-think turn
has no start tag by design.

It had one false positive in 33 lazy `gpt-oss-constrain` probes. In
`skip-analysis-forced`, the model wrote a whole commentary message before
`final <|constrain|>json`. The grammar did arm, but only after token 16.
That costs a zero-think retry, not a wrong answer. It happened only with
analysis banned.

`glm-unarmed-guarded` shows the abort working. After 16 tokens of
`` ```json\n{\n "action": "reply", … ``, the client dropped the stream
(stop `guard`, nothing appended).

**The retry must be zero-think.** §4.4 allows a retry "with the start tag
prefilled". By point 1, that never arms the budget:

- gpt-oss ran on for 174 and 285 tokens with no cap and no grammar;
- GLM ran to `n_predict` (549).

The zero-think retry works on both models (canary 4/4). It prefills a
closed thinking block and applies the grammar from token 0.

## `<think>` models: GLM-4.7-Flash never opens `<think>`

GLM's chat template puts `<think>` in the generation prompt. Prompted to
end at `<|assistant|>`, as §4.4 says, the model never generates `<think>`.
It answers at once, usually as `` ```json `` (0/12 turns generated the start
tag). So neither the budget nor the lazy grammar ever arms. Prefilling
`<think>` makes it think, but by point 1 the budget still does not arm:
549 tokens, stopped at `n_predict`.

**A client-side budget works.** `clientBudget` in `thinkcap.go` makes two
requests per turn:

1. **Phase 1:** prompt with `<think>` prefilled and
   `n_predict = MaxThinkTokens`. The client stops the stream when `</think>`
   appears.
2. If the cap was hit first, the client appends the budget message and
   `</think>` itself.
3. **Phase 2:** the same prompt plus the phase-1 tokens, with the grammar
   from token 0 (not lazy).

| probe | thinking | phase-2 new tokens | phase-2 `prompt_n` | canary |
|---|---|---:|---:|---:|
| `client-budget` (cap 24) | stopped at the cap, message + `</think>` appended | 37 | 14 | 3/3 |
| `client-budget-natural` (cap 400) | the model closed `</think>` at 69 and 101 tokens | 69 / 101 | 1 | 2/2 |

The append-only prompt holds, so phase 2 reads only what the client added:
14 tokens after a forced stop, 1 after a natural one. The extra cost is one
HTTP round trip and one prompt evaluation per turn.

`preserved_tokens` is required, as §4.4 says. Without it the server
returns HTTP 400:
`Grammar trigger word should be marked as preserved token: </think>`.
The GLM runs sampled at temperature 0.7 and top_p 1.0.

## What §4.4 should say (for LTRL-256)

1. **Harmony profile:** use `gpt-oss-constrain`'s values from the table
   above. Add `<|constrain|>` to `preserved_tokens`.
2. **New rule: every trigger must also end the budget.** A trigger that
   is not also an end tag (or the end of one) arms the grammar only if the
   model never started thinking.
3. **Root prefix with several triggers:** `root` begins with a choice
   between the trigger headers, as in the table. Replace "prefix `root`
   with the profile's exact trigger sequence".
4. **Unarmed guard:** abort if neither the start tag nor any trigger has
   appeared within 16 tokens. Do not accept `{`.
5. **Guard retry:** always retry with zero-think. Delete "with the start
   tag prefilled": at the pin, a prefilled start tag never arms the
   budget.
6. **`<think>` row:** the in-request budget works only for models that
   generate the start tag themselves. A model whose template prefills it,
   such as GLM-4.7-Flash, needs the client-side two-request budget or
   zero-think. "LightRail does not split thinking and acting into two
   requests" needs this exception. `lr model onboard` should probe for it:
   if 16 tokens pass with no start tag, mark the model `client_budget`.
7. **Unchanged and confirmed:**
   - the end-tag rule;
   - `reasoning_budget_message` must be non-empty;
   - zero-think;
   - trigger replay into the grammar (the forced sequence's
     `<|channel|>final<|message|>` was consumed by `root`).

## Limits of this run

- gpt-oss samples at temperature 0.2. GLM samples at 0.7. The counts are
  small (2–20 per probe), so they show which headers occur, not how often.
- `think_tokens` is counted against the first end tag only. It reads `-1`
  for turns that left analysis through `<|constrain|>`.
- The probes did not use `SafeTokenizer`. `natural-3`, `-6`, `-13` and
  `-16` quote Harmony delimiters, so their prompts contain real
  delimiters (Question 3a). Clean turns missed the §4.4 trigger just as
  often, so the conclusions hold.
- GLM was run as IQ3_XXS with flash attention on and q8_0 K/V, not as a
  candidate for production use.

## Files

- Harness: `spike/harness/thinkcap.go`. Profiles `glm`, `gpt-oss-dual`
  and `gpt-oss-constrain` are in `session.go`.
- Tests:
  - `thinkcap_test.go`: canary grammar, detectors.
  - `thinkcap_fixture_test.go`: replays six captured streams through the
    collector and the guard. Each fixture has the probe's own verdict as
    its first line.
- Logs: `spike/logs/q3b/`.
  - `*.thinkcap.jsonl`: one line per probe.
  - `*.turns.jsonl`: conversations.
  - `q3b-*.txt`: console output.
  - Chunk logs stay on lenovo-llm in `~/spike/logs/q3b/`.
