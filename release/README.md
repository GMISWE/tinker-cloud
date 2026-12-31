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

### Tinker SDK versions

The exact `tinker` releases this server was run against. Read on `main` at `ae2918f`, 2026-12-08: the 359 tests of
`tests/conformance/` on the `fake` backend, Python 3.12.13, each release installed alone under the server's pins
(`.github/server-requirements.txt`) the way the CI `conformance` job installs it. ✅ means every test passed. To work
against this server, install one of the releases marked ✅.

The row for 0.43.0, which came out on 2026-12-09, was added on 2026-12-16. It was run twice. One run is at `ae2918f`,
so it compares with the other rows (359 tests). The other is on `main` at `97a1716`, which has 427 conformance tests.

| `tinker` | Result | Fork branch |
| --- | --- | --- |
| 0.43.0, newest on PyPI on 2026-12-16 | ✅ 359 passed at `ae2918f`; ✅ 427 passed on `main` at `97a1716` | [`sdk/0.43.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.43.0) |
| 0.42.0 | ✅ 359 passed | [`sdk/0.42.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.42.0) |
| 0.41.0 | ✅ 359 passed | [`sdk/0.41.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.41.0) |
| 0.40.1 | ✅ 359 passed | [`sdk/0.40.1`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.40.1) |
| 0.40.0 | ✅ 359 passed | [`sdk/0.40.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.40.0) |
| 0.39.2 | ✅ 359 passed | [`sdk/0.39.2`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.39.2) |
| 0.39.1 | ✅ 359 passed | [`sdk/0.39.1`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.39.1) |
| 0.39.0 | ✅ 359 passed | [`sdk/0.39.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.39.0) |
| 0.38.0, the oldest supported (`tests/conformance/SDK_MIN`) | ✅ 359 passed | [`sdk/0.38.0`](https://github.com/GMISWE/tinker_gmi/tree/sdk/0.38.0) |
| 0.37.0 | ⛔ 43 failed, 316 passed; the version test is one of the 43 | none |

Releases older than 0.37.0 were not run for this reading.

- **What the result covers.** The server's own code on the `fake` backend, which every backend shares. No GPU backend is
  read against a particular SDK release, so a backend column below does not say which release it was run with.
- **Fork branches.** `GMISWE/tinker_gmi` keeps one branch for each release marked ✅: that release's source and one
  commit, which adds an optional `loss_fn_outputs` to `OptimStepResponse` for a backend that returns the per-sample
  outputs with the optimizer step. The results above were read with the PyPI packages, not with these branches.
  From 0.39.1 the SDK holds a Rust extension, so installing a branch builds it and needs a Rust toolchain.
  `scripts/deploy_tinkercloud.sh` bundles no Rust source: its `TINKER_GMI_REF` takes `sdk/0.38.0` or `sdk/0.39.0`.
- **Protobuf runtime.** From 0.40.0 the SDK ships a `tinker_public.proto` that differs from the server's copy in
  `training/proto`. A process that imports both fails under the default C protobuf runtime: 0.41.0 on it gives 5
  collection errors, `duplicate file name tinker_public.proto`. The rows from 0.40.0 up were read with
  `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`, as the CI job does for the newest release. The rows below 0.40.0 used
  the default runtime.
- **Keeping it current.** CI reads the oldest supported release and the newest on PyPI on every pull request. Another
  release gets its row by hand: install it alone under those pins, run `python -m pytest tests/conformance` with
  `NUM_GPUS=1`, add the row with the commit and the date of the reading, and push its `sdk/<version>` branch.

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
| `forward_backward`, `score_centering` | ⛔ | ⛔ | ⛔ | ✅ | ⛔ | ✅ |
| `forward_backward`, `dro` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ✅ |
| `forward_backward`, `stable_reinforce`, `custom` | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ | ⛔ |
| `[N, K]` `target_tokens` | ⛔ | ⛔ | ✅ under `cross_entropy` | ⛔ | ⛔ | ⛔ |
| Proto bodies, sparse tensors, zstd | ❔ | ❔ | ❔ | ❔ | ❔ | ✅ |
| Image chunks in `model_input` | ⛔ | ❔ | ➖ | ⛔ | ➖ | ❔ |
| `optim_step`, AdamW | ✅ at the server's clip, betas, eps and weight decay only | ✅ | ✅ | ✅ | ✅ | ✅ |
| `optim_step`, Dimuon | ⛔ | ⛔ | ⛔ | ✅ a stand-in: the algorithm is unpublished | ⛔ | ✅ |

`stable_reinforce` is refused because Tinker has not published its objective, and so is the
`record_stability_info=true` its sampling needs. A recipe that trains with it by default, such as `math_rl`, needs
another loss: `loss_fn=importance_sampling`, or on automodel `score_centering`. `custom` runs client-side: the server
tells the SDK so.

`score_centering` reads the sampler's top-k at each position, sampled with `topk_sample_logprobs=K` (at most 20 on
automodel) and sent back as `sampler_topk_token_ids` and `sampler_topk_logprobs`, `[T, K]` each: at a sampled
position the row of the SDK's `topk_logprobs_np`, elsewhere the SDK's empty cell `(0, -99999.0)`. automodel's vLLM
returns raw logprobs, from before temperature, top-p and top-k: they are
the distribution a token was drawn from only at temperature 1 with neither filter, so sample that way for this loss.
The server keeps no state and cannot check it.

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
| `chat_sl` | — | **Parity** on three models, newest 2026-12-28: [readings per model](#chat_sl-on-nemo_rl-per-model) | — | — |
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

### `chat_sl` on nemo_rl, per model

Each run trains on tulu3 with the settings of Tinker's sweep and reads the final test NLL. "Parity" is a final
test NLL within 0.005 of Tinker's number.

| Model | Date | LoRA rank, lr | Test NLL | Tinker's | Verdict |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-120b | 2026-11-18 | 16, 3e-4 | 0.5033 | 0.5032 | **Parity** ([W&B report](https://wandb.ai/zhuguoliangcs-gmi-cloud/TinkerCloud-GMICloud-GavinZhu/reports/gpt-oss-120b-on-TinkerCloud:-test-NLL-vs-Tinker--VmlldzoxODMyNzIyOQ==)) |
| Qwen3-8B | 2026-12-28 | 16, 3e-4 | 0.5406 | 0.5438 | **Parity** |
| Llama-3.1-8B | 2026-12-28 | 16, 3e-4 | 0.5890 | 0.5863 | **Parity** |
| Llama-3.2-1B | 2026-12-28 | 16, 3e-4 | 0.8108 | 0.8038 | Ran; 0.0070 above |

The three runs of 2026-12-28 score the test NLL with the Megatron sampler. Llama-3.2-1B ties its output layer to
the embedding, so the server did not train the unembedding LoRA that Tinker trains.

## Release testing

No release exists yet. Each release gets a section here with its tag, the SDK range it was tested with, and a copy
of the two tables above as read on its tag.

## Cutting a release

1. **Freeze.** Pick the commit on `main`. CI is green on it at both ends of the SDK range.
2. **Read the tables on that commit.** Rerun the `tests/gpu/` suites of every backend the release claims, and each
   recipe cell the release wants to keep as "Ran" or "Parity". A cell that was not rerun keeps its old date.
3. **Tag.** Tag the commit, and add the release's section above with the tables as read.
