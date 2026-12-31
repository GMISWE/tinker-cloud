# Backends

One directory per backend; the directory list is the list of backends. Each
implements the `TrainingBackend` ABC in `base.py` and registers in
`factory.py`. A backend owns its `builder.py` (request → launch config),
`converter.py` (wire datums → native tensors), `config.py` and the engine
integration; nothing backend-specific lives outside its directory.

## Wire fields and what each converter makes of them

Tinker sends `Datum` objects: `model_input` tokens plus `loss_fn_inputs`
as `TensorData`. The per-token fields and their native names:

| Wire (SDK)               | Miles (`List[Tensor]` per sample) | NeMo RL (`BatchedDataDict` [B, S]) | Automodel (per-request batch) |
|--------------------------|-----------------------------------|------------------------------------|-------------------------------|
| `tokens`                 | `tokens`                          | `input_ids`                        | `input_ids`                   |
| `loss_masks` / `weights` | `loss_masks` + `weights`          | `token_mask`                       | `weights`                     |
| `advantages`             | `advantages`                      | `advantages`                       | `advantages`                  |
| `logprobs`               | `log_probs`                       | `prev_logprobs`                    | `logprobs`                    |
| `target_tokens`          | appended as the final target      | shifted labels                     | `target_tokens`               |
| `sequence_ratio_mask` (gspo) | not served (400)             | not served (400)                   | `sequence_ratio_mask`, ≥1 mark per datum |
| `sampler_topk_token_ids`, `sampler_topk_logprobs` (score_centering) | not served (400) | not served (400) | `[T, K]` each; the SDK's empty cell `(0, -99999.0)` is an absent slot |
| (computed)               | padding to the DP width           | `input_lengths` [B], `sample_mask` [B] | row sums, rank shards     |

The unit tests under `tests/unit/backends/<name>/test_converter.py` are the
executable form of this table.

TorchTitan (`torchtitan/converter.py`) serves `cross_entropy` on full weights and reads `tokens`,
`target_tokens` and `weights` only; any other loss input is refused. A pass is one microbatch per
rank, a single row:

| Wire (SDK)      | TorchTitan microbatch ([S] per rank)                                   |
|-----------------|------------------------------------------------------------------------|
| `tokens`        | `input`: the rank's data back to back, then padding                    |
| `target_tokens` | `labels`, same layout; the logits at position t score `labels[t]`      |
| `weights`       | `weights`, 0 on padding; the loss is `sum(weights * -logprob)`          |
| (computed)      | `positions` restart at 0 at each datum; `padding_mask`; `used` tokens  |

## Samplers (nemo_rl)

`NEMORL_SAMPLER` picks the engine that samples:

| | `vllm` (default) | `megatron` (needs `NEMORL_MEGATRON=1`) |
|---|---|---|
| weights | its own copy, refit after a step | the trainer's own parameters; a model with experts has a second copy |
| kernels | its own | the trainer's, batch-invariant on both sides unless `NEMORL_MEGATRON_BATCH_INVARIANT=false` |
| sampled logprob against `forward` | close | the same bits, at temperature 1 without top-p or top-k, in batch-invariant mode |
| stop strings, top-k logprobs | served | refused with a 400 |
| layout | colocated or split | colocated |
| `train_attn` on Gated DeltaNet layers (Qwen3.5) | DTensor worker: refused; Megatron worker: not run | adapts `linear_qkv` and `linear_proj`, which such a layer does not have: its `in_proj` and `out_proj` get no adapter, where Tinker's adapter covers `in_proj_qkv`, `in_proj_z` and `out_proj` |
| vision-language models | accepted | the language model alone; dynamic batching as for a text model; a `forward` or `forward_backward` datum with an image is refused with a 400. A sample's prompt with an image is refused with a 400 on every backend and sampler |

`tests/gpu/test_nemo_rl_megatron_sampler.py`, `test_nemo_rl_megatron_sampler_moe.py`, `test_nemo_rl_megatron_sampler_qwen35.py`
and `test_nemo_rl_megatron_sampler_chunk.py` hold these.

## Optimizer state files (automodel)

A training checkpoint root holds the interchange adapter (`hf_adapter/`) and the
tenant's optimizer state under `optimizer/`, one file named for the family
(`backends/automodel/adapter.py`):

| family | file | keys per LoRA parameter |
|---|---|---|
| `adamw` | `optimizer/adamw.safetensors` | `<peft key>.exp_avg`, `.exp_avg_sq`, `.step` |
| `dimuon` | `optimizer/dimuon.safetensors` | `<peft key>.momentum` |

The family is read from the file name. A load with `optimizer=true` across
families is refused at the API with a 400 naming both families (the checkpoint
record carries the family); a mismatching file that reaches the worker is a
`StateMismatch`. A weights-only load crosses families, which is how a run
switches optimizer.
Before the first step the file exists and is empty. Each backend declares the
families it serves in `SUPPORTED_OPTIMIZERS`; TinkerCloud's `dimuon` is a
stand-in for Thinking Machines' unpublished algorithm (`dion.Muon` applied to
each LoRA factor, weight decay 0, dion's `spectral_norm` learning-rate scaling).
