# verl backend

The `verl` backend serves full fine-tuning on [verl](https://github.com/verl-project/verl)'s FSDP
engine, and the primitives that distillation from several teachers needs:

- **Full models, not only adapters.** Each model is its own worker group; `optim_step` applies
  the step's AdamW parameters and its `grad_clip_norm`.
- **Per-candidate cross-entropy.** `cross_entropy` takes `(N, K)` targets and signed weights and
  returns `(N, K)` logprobs, so a loss over the K best tokens of each position is one call.
- **Teachers beside the student.** A teacher is a forward-only model on the student's GPUs
  (`TINKERCLOUD_VERL_MODELS_PER_GPU`). One pass runs at a time, so models never compete for memory.
- **Top-K sampling.** `sample` returns the K best logprobs at each position. The vLLM sampler
  sleeps while any model trains and wakes for the next sample.

The tinker-cookbook recipe `recipes/distillation/mopd` uses all four: a 3B student, three teachers
and one sampler on four GPUs. Deploy it with `scripts/deploy_tinkercloud.sh --profile verl`, or start the server
with `python -m training --backend verl` inside a verl environment, after
`export TINKERCLOUD_STATE_URL=$(scripts/lib/state_server.sh start <dir>)`, the state server (Valkey) it needs. Its settings:
[docs/configuration.md](../../../docs/configuration.md#backend-verl).
