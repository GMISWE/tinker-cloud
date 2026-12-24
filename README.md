<p align="center"><img src="docs/tinkercloud-wordmark.svg" alt="TinkerCloud" width="720"></p>

An open training server for the [Tinker](https://thinkingmachines.ai/tinker/) API. Training loops
written against the Tinker SDK (RL, SFT, DPO, distillation) run unchanged on your own GPUs, on the
training engine you choose.

```
tinker SDK / tinker-cookbook ──HTTP──▶ TinkerCloud ──▶ one backend ──▶ Ray actors on your GPUs
                                                        Miles · NeMo RL · Automodel · verl · Megatron-Bridge · TorchTitan · MLX
```

## One training run across three backends

<p align="center"><img src="docs/relay-across-backends.png" alt="Train NLL of one Qwen3-8B LoRA run whose three epochs run on Miles, NeMo RL and verl in turn" width="900"></p>

One LoRA training program on Qwen3-8B ran its three epochs on three backends in turn: Miles, then NeMo RL, then
verl, each on four GPUs. **Note that each backend can converge to the same target independently, the sequence of backend is selected in random**. Only the adapter crossed each switch: one backend saved it in the PEFT layout and the next
loaded it (`training/checkpoints/interchange.py`); the optimizer state did not cross. The bottom strip is the
per-step difference against the runs that stayed on NeMo RL or verl: the relay ends 0.0062 nats per token below
them, averaged over the last epoch. The NeMo RL leg is dashed: that backend reports its loss at the optimizer step,
so its per-step values are the backend's aggregate loss. Measured in August 2026.

## News

- **next** We are bringing tml's KL0 gate to tinkercloud.
- **2026-12-16** The server passes the conformance suite on tinker SDK 0.43.0; [release/README.md](release/README.md)
  lists every SDK release it was run against ([#406](https://github.com/GMISWE/tinker-cloud/pull/406), [#338](https://github.com/GMISWE/tinker-cloud/pull/338)).
- **2026-12-13** New `torchtitan` backend: full-weight supervised training on TorchTitan ([#373](https://github.com/GMISWE/tinker-cloud/pull/373)).
- **2026-12-10** New `mlx` backend and `--target mac`: LoRA training on an Apple Silicon Mac ([#340](https://github.com/GMISWE/tinker-cloud/pull/340), [#358](https://github.com/GMISWE/tinker-cloud/pull/358), [#359](https://github.com/GMISWE/tinker-cloud/pull/359)).
- **2026-12-08** [release/README.md](release/README.md): the API features and recipes each backend serves ([#335](https://github.com/GMISWE/tinker-cloud/pull/335)).
- **2026-12-07** `cispo` on the `nemo_rl` and `verl` backends ([#292](https://github.com/GMISWE/tinker-cloud/pull/292)).
- **2026-12-04** Several engines behind one gateway, each serving its own base models (`TINKERCLOUD_ENGINES`)
  ([#300](https://github.com/GMISWE/tinker-cloud/pull/300)).
- **2026-12-02** `--target slurm`: the deploy runs a profile as one Slurm job, through pyxis and enroot ([#296](https://github.com/GMISWE/tinker-cloud/pull/296)).
- **2026-11-18** gpt-oss-120b on `chat_sl` (tulu3) reaches test NLL 0.5033, against Tinker's published 0.5032
  ([#225](https://github.com/GMISWE/tinker-cloud/pull/225)).
- **2026-11-11** `verl`: `(N, K)` cross-entropy, teachers on the student's GPUs and top-K sampling, for distillation
  from several teachers ([#172](https://github.com/GMISWE/tinker-cloud/pull/172)).
- **2026-11-09** Ray admits only processes holding the deployment's token; a model's repository code runs only when
  the operator trusts it ([#147](https://github.com/GMISWE/tinker-cloud/pull/147), [#129](https://github.com/GMISWE/tinker-cloud/pull/129)).

## Why TinkerCloud

- **One API, any engine.** The backend is chosen when the server starts (`--backend <name>`). Client
  code never changes, whether the engine is Megatron or FSDP and whether it trains adapters or full
  models.
- **The Tinker primitives, kept exact.** `forward_backward`, `optim_step`, `sample` and the
  checkpoint calls keep their documented meaning on every backend. A model's requests run in
  program order, a retried request is idempotent, and every result is validated against its
  response model before a client can read it.
- **Shared GPUs.** Many LoRA tenants train on one model replica set and sample from one vLLM
  (Automodel). Several full models, a student and its teachers, share the same GPUs (verl).
- **Checked on real recipes.** The tinker-cookbook recipes below run end to end with their published
  hyperparameters. The unit suites run on every pull request, and a conformance suite checks the
  protocol against a CPU backend.
- **Deployable as it stands.** One script deploys to Kubernetes or docker. Ray runs with token
  authentication, the pod ships with a NetworkPolicy that admits only the API port, model
  repository code runs only for models the operator lists, and `TINKERCLOUD_DEPLOYMENT=production` refuses the public
  dev key.
- **Portable checkpoints.** Adapters are saved in PEFT layout and can be exported through signed
  download URLs.

## Backends

One server process serves one backend. Each implements the same `TrainingBackend` interface
(`training/backends/`). 
Megatron_bridge will be merged to MLM module and without further request we will not support new backends.

| Backend | Engine | Serves | Notes |
|---|---|---|---|
| `nemo_rl` | NeMo RL on Megatron-Bridge | RL, SFT and DPO recipes | Most recipes run: [release/README.md](release/README.md#recipes) |
| `automodel` | NeMo Automodel, FSDP2 | LoRA: many tenants per training group | AdamW and a Muon-family optimizer; one vLLM per base model |
| `verl` | verl, FSDP | Full fine-tuning; per-candidate `cross_entropy` | Multi-teacher distillation: see [its README](training/backends/verl/README.md) |
| `miles` | Miles on Megatron | `cross_entropy`, `importance_sampling`, `ppo` | A pool of LoRA adapters per base model |
| `megatron_bridge` | Megatron-Bridge | `cross_entropy`, `classification_ce` (sequence classification) | Experimental |
| `torchtitan` | TorchTitan, FSDP | Full fine-tuning; `cross_entropy` | Experimental: no sampler, no LoRA; Qwen3 0.6B and 1.7B |
| `mlx` | MLX, one Apple Silicon Mac | LoRA; `cross_entropy`, `importance_sampling`, `ppo` | No Ray, no container: `--target mac` |
| `fake` | none (CPU) | Deterministic stand-in | Runs the protocol suite without a GPU |

## Documentation

- [Deploy and run a recipe](docs/deploy.md)
- [Configuration](docs/configuration.md): the settings of the server and of each backend
- [Find experiment checkpoints](docs/checkpoint-search.md): search saved checkpoints by metadata, type and base model
- [Release status](release/README.md): the API features, SDK releases and recipes each backend serves
- [The server's code](training/README.md), [the backends' wire formats](training/backends/README.md),
  [tests](tests/README.md), [contributing](CONTRIBUTING.md)
