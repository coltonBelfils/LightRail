# Layer 0: which staged models load in the pinned build (LTRL-64)

Run on lenovo-llm, 2026-12-20, `llama-server` at `e14727229`, 15 W, nothing else running.
Every file in `/var/lib/lightrail/models` was started with the §4.1 flags at
`-c 16384 -t 8 -tb 8 --load-mode none --cache-ram 0 --ctx-checkpoints 2 --spec-type none --jinja`
and the default `-ub` (512), in two cache setups:

- **on**: `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` (the §4.1 default)
- **off**: `--flash-attn off --cache-type-k q8_0 --cache-type-v f16` (the primary's setup, §4.1 item 1)

Each load then answered one chat request ("Write a Python function that returns the
square of x. Reply with code only.", 64 tokens, temperature 0) through `/v1/chat/completions`.
"Available" is `MemAvailable` right after loading, before any context is filled: it does not
include the attention-score buffer that flash attention off commits as the context fills
(256 MiB for Qwen3-Coder at `-ub 128`, more at `-ub 512`; §4.1 item 1). The budget is 1,172 MiB.
Swap stayed at 44–53 MiB throughout. Raw results: `~/spike/logs/load/results.tsv` on lenovo-llm.

| GGUF | Setup | Loads | Available | Context | Gen tok/s | Reply |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` | on | yes | 2,913 MiB | 16,384 | 15.9 | correct code |
| | off | yes | 2,119 MiB | 16,384 | 15.2 | correct code |
| `Devstral-Small-2-24B-Instruct-2512-IQ4_XS` | on | yes | 1,510 MiB | 16,384 | **1.6** | correct code |
| | off | yes | **887 MiB** | 16,384 | 1.6 | correct code |
| `gemma-4-26B-A4B-it-UD-IQ4_XS` | on | yes | 1,666 MiB | 16,384 | 5.4 | thinks first (64 tokens all reasoning) |
| | off | yes | 1,389 MiB | 16,384 | 5.3 | thinks first |
| `GLM-4.7-Flash-UD-IQ3_XXS` | on | yes | 2,183 MiB | 16,384 | 6.2 | thinks first |
| | off | **no** | | | | `model does not support different K (q8_0) and V (f16) cache types` |
| | off, `f16` K and V | yes | 1,819 MiB | 16,384 | 6.7 | |
| `GLM-4.7-Flash-UD-Q3_K_XL` | on | yes | 1,400 MiB | 16,384 | 11.4 | thinks first |
| | off | **no** | | | | same error |
| | off, `f16` K and V | yes | **1,011 MiB** | 16,384 | 9.6 | |
| `gpt-oss-20b-mxfp4` (copied from Ollama) | on | yes | 1,610 MiB | 16,384 | 7.3 | muddled: reasoning text in `content` (no chat template, see below) |
| | off | yes | 1,495 MiB | 16,384 | 6.8 | same |
| `Ling-Coder-lite.i1-Q4_K_M` | on | yes | 3,886 MiB | **4,096** | 15.5 | correct code |
| | off | yes | 3,629 MiB | 4,096 | 14.9 | correct code |
| `qwen2.5-coder-0.5b-instruct-q8_0` (draft) | on | yes | 14,256 MiB | 16,384 | 50.6 | correct code |
| | off | yes | 14,143 MiB | 16,384 | 48.9 | correct code |
| `Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS` (primary) | on | yes | 1,928 MiB | 16,384 | 8.5 | correct code |
| | off | yes | 1,589 MiB | 16,384 | 8.0 | correct code |

Every file loads with the §4.1 defaults. Generation speeds are for a 64-token reply on an
empty context, not the heat-soaked rates of Question 5.

## Findings

1. **GLM-4.7-Flash cannot mix K and V cache types.** It is an MLA model: V is not cached
   separately, and llama.cpp refuses different K and V types. With flash attention off it needs
   `f16` for both. Onboarding (§4.3) must try that combination for MLA models. The `UD-Q3_K_XL`
   file then leaves only 1,011 MiB, below the budget; the `UD-IQ3_XXS` file leaves 1,819 MiB
   before its score buffer.
2. **gpt-oss: parse_special false does not protect the Harmony delimiters.** At load the pinned
   build re-marks `<|channel|>`, `<|message|>`, `<|start|>` and `<|constrain|>` as USER_DEFINED
   (log: `setting token '<|channel|>' (200005) attribute to USER_DEFINED`), and `/tokenize` with
   `parse_special: false` turns literal `<|start|>`, `<|channel|>`, `<|message|>`,
   `<|constrain|>` and `<|end|>` into their control token IDs (200006, 200005, 200008, 200003,
   200007). Only `<|return|>` stays text. A repository file containing those strings would inject
   real Harmony delimiters, which §4.1 item 4 says cannot happen. This comes from llama.cpp, not
   the file, so an upstream GGUF very likely behaves the same. Qwen3-Coder is not affected
   (a literal `<|im_end|>` stays text). Question 3a (LTRL-67) must settle the fix before Layer 1.
   One option: split untrusted text before every `<|` and tokenize the pieces separately, then
   assert that no special token ID appears in untrusted spans.
3. **The Ollama copy of gpt-oss has no chat template.** `/props` shows llama-server's generic
   ChatML fallback (208 characters, no `<|channel|>`), because Ollama keeps templates outside the
   GGUF. `/v1/chat/completions` therefore renders the wrong format. LightRail renders Harmony
   itself as token IDs (§4.1 item 4), which worked in the spike runs (LTRL-63, LTRL-240), so the
   file is usable for LightRail. Anything that relies on llama-server's own template (for
   example `--jinja` reasoning parsing) needs `ggml-org/gpt-oss-20b-GGUF`, which carries the
   Harmony template, or `--chat-template-file`. The task's "two Ollama blobs" were already
   staged as one file in LTRL-60.
4. **Devstral-Small-2-24B is too slow to matter**: 1.6 tok/s on an empty context (dense 24B),
   and with flash attention off it leaves 887 MiB, below the budget.
5. **Ling-Coder-lite is capped at 4,096** (`the slot context (16384) exceeds the training
   context of the model (4096) - capping`), as §4.2 says.
6. **gemma-4 and GLM-4.7-Flash think before answering**; 64 tokens were all reasoning. Their
   think tags and budgets belong to Question 3b (LTRL-68).
7. Other warnings, harmless here: `special_eot_id/eom_id is not in special_eog_ids` (GLM),
   `control-looking token '</s>' was not control-type` (DeepSeek, gemma-4, both Qwen files),
   `--cache-idle-slots requires --cache-ram, disabling` (all), and a repeated-flag deprecation
   fixed in LTRL-253.
