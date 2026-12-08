# TinkerCloud, release status

This page says what a TinkerCloud release serves: which parts of the Tinker API each backend serves, and which
tinker-cookbook recipes have run on each backend. A release copies both tables as they stand at its tag.

Readings: `main` at `6362517`, 2026-12-08. No release is tagged yet.

## How to read a cell

| Mark | Meaning |
| --- | --- |
| ✅ | Served. |
| ⛔ | Refused by name: a 4xx answer, or a failed future, that names the feature. |
| ➖ | Not served, and the answer does not name the feature. |
| ❔ | Not checked: no test or run stands behind the cell. |

A cell is as strong as the check behind it. Two kinds of check exist today:

- **CI, every pull request:** `tests/conformance/` drives the server through the `tinker` SDK on the `fake`
  backend, with no GPU. It runs at the oldest supported SDK (`tests/conformance/SDK_MIN`, now 0.38.0) and at the
  newest SDK on PyPI.
- **By hand, on GPUs:** `tests/gpu/` holds live tests for `automodel`, `nemo_rl` and `verl`. `miles` and
  `megatron_bridge` have unit tests only. No GPU job runs on a schedule, so a GPU cell carries the date of its run.

## Tinker API compatibility

Rows are what a Tinker SDK client can ask for. The `fake` column is what CI proves about the server's own code,
which every backend shares.

### Training

| API | miles | nemo_rl | verl | automodel | megatron_bridge | fake |
| --- | --- | --- | --- | --- | --- | --- |
| `create_model` with LoRA | ✅ | ✅ | ✅ | ✅ | ✅ classification models only | ✅ |
| `create_model`, full fine-tune | ❔ | ❔ | ✅ | ⛔ | ➖ | ✅ |
| create-via-load | ❔ | ❔ | ❔ | ❔ | ❔ | ✅ |
| `forward` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `forward_backward`, `cross_entropy` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `forward_backward`, `importance_sampling` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ |
| `forward_backward`, `ppo` | ✅ at the server's clip range only | ✅ | ✅ | ✅ | ⛔ | ✅ |
| `forward_backward`, `cispo` | ⛔ | ✅ | ✅ | ✅ | ⛔ | ✅ |
| `forward_backward`, `gspo` | ⛔ | ⛔ | ⛔ | ✅ | ⛔ | ✅ |
| `forward_backward`, `dro` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ✅ |
| `forward_backward`, `stable_reinforce`, `custom` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ |
| `[N, K]` `target_tokens` | ⛔ | ⛔ | ✅ under `cross_entropy` | ⛔ | ⛔ | ⛔ |
| Proto bodies, sparse tensors, zstd | ❔ | ❔ | ❔ | ❔ | ❔ | ✅ |
| Image chunks in `model_input` | ⛔ | ❔ | ➖ | ⛔ | ➖ | ❔ |
| `optim_step`, AdamW | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `optim_step`, Dimuon | ⛔ | ⛔ | ⛔ | ✅ a stand-in: the algorithm is unpublished | ⛔ | ✅ |

`stable_reinforce` is refused because Tinker has not published its objective. `custom` runs client-side: the
server tells the SDK so.

### Sampling

| API | miles | nemo_rl | verl | automodel | megatron_bridge | fake |
| --- | --- | --- | --- | --- | --- | --- |
| `sample` | ✅ | ✅ | ✅ one sampling model per server | ✅ | ⛔ | ✅ |
| `seed`, stop strings, stop token ids | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ |
| `topk_sample_logprobs` | ⛔ | ✅ | ✅ at temperature > 0 | ❔ | ⛔ | ✅ |
| `topk_prompt_logprobs` | ⛔ | ✅ | ⛔ | ❔ | ⛔ | ✅ |
| Prompt logprobs (`compute_logprobs`) | ✅ | ✅ | ➖ | ✅ | ⛔ | ✅ |
| Base-model sampling | ⛔ | ⛔ | ⛔ | ✅ | ⛔ | ✅ when configured |
| `target_prompt_logprobs`, `prompt_alt_tokens_k`, `record_stability_info` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ |

### Weights, sessions and futures

| API | miles | nemo_rl | verl | automodel | megatron_bridge | fake |
| --- | --- | --- | --- | --- | --- | --- |
| `save_weights`, `load_weights` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `save_weights_for_sampler`, snapshot | ✅ | ✅ | ✅ | ✅ | ❔ | ✅ |
| `save_weights_for_sampler`, inflight | ⛔ | ⛔ | ⛔ | ✅ | ⛔ | ✅ |
| External weights export (LoRA) | ❔ | ✅ 2026-10-09 | ❔ | ❔ | ❔ | ✅ |
| Checkpoint TTL, overwrite, metadata, list, delete | ❔ | ❔ | ❔ | ❔ | ❔ | ✅ |
| Sessions, training runs | ❔ | ❔ | ❔ | ❔ | ❔ | ✅ |
| Futures: retrieve, poll, cancel, `seq_id` retries | ❔ | ✅ 2026-10-08 | ❔ | ❔ | ❔ | ✅ |
| `copy_weights`, projects other than `default` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ |

The rows of this table run in server code that no backend replaces. A ❔ here means "proved on `fake` in CI, not
read on this backend's GPUs".

## Recipes

Rows are the recipes of [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook). A cell holds
the newest run on record. Every run was started by hand: none is a CI job. "Ran" means the recipe trained end to
end and its metric moved the right way. "Parity" means its result matched the number Tinker published.

| Recipe | miles | nemo_rl | verl | automodel |
| --- | --- | --- | --- | --- |
| `sl_basic` | Ran 2026-07, 30 steps | Ran 2026-08 | Ran 2026-08, 30 steps | Ran 2026-10-30, 30 steps |
| `sl_loop` | — | Ran 2026-03 | — | — |
| `rl_basic` | Ran 2026-08-31, 30 steps | Ran 2026-08-04 | Ran 2026-08-03, 15 steps | Ran 2026-10-30, 3 steps |
| `rl_loop` | — | Ran 2026-03 | — | — |
| `math_rl` | ❔ | Ran 2026-09-04 | — | — |
| `chat_sl` | — | **Parity** 2026-11-18: gpt-oss-120b, test NLL 0.5033 against 0.5032 | — | — |
| `multiplayer_rl/guess_number` | — | Ran 2026-07-06 | — | — |
| `preference/shorter` | — | Ran 2026-07-06 | — | — |
| `preference/dpo` | — | Runs; converges slower than the recipe's README, open | — | — |
| `harbor_rl` | — | Smoke 2026-07-29 | — | — |
| `distillation/on_policy_distillation` | — | — | — | Ran 2026-11-10, 100 steps; no benchmark verdict |
| `distillation/off_policy_reasoning` | — | — | — | Smoke only |
| `distillation/mopd` | — | — | Ran 2026-11-14 at the reference's sizes; trajectory not yet reproduced | — |
| `vlm_classifier` | — | Ran 2026-04-14 with loss 0: not a pass, open | — | — |
| `multiplayer_rl/text_arena`, `multiplayer_rl/twenty_questions`, `preference/rlhf`, `prompt_distillation`, `code_rl`, `verifiers_rl` | — | — | — | — |
| `audio`, `decisions`, `forecasting`, `rl_numerics_check`, `rubric`, `sdft`, `search_tool`, `true_thinking_score` | — | — | — | — |

"—" means no run on record. `megatron_bridge` serves classification models, which no tinker-cookbook recipe
trains; `fake` trains nothing.

The `sl_basic` cells for miles, verl and automodel come from a 30-step driver with the recipe's data and
hyperparameters, not from the recipe's own entry point.

## Release testing

No release exists yet. Each release gets a section here with its tag, the SDK range it was tested with, and a copy
of the two tables above as read on its tag.

## Cutting a release

1. **Freeze.** Pick the commit on `main`. CI is green on it at both ends of the SDK range.
2. **Read the tables on that commit.** Rerun the `tests/gpu/` suites of every backend the release claims, and each
   recipe cell the release wants to keep as "Ran" or "Parity". A cell that was not rerun keeps its old date.
3. **Tag.** Tag the commit, and add the release's section above with the tables as read.
