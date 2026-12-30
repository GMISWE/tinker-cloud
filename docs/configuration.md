# Configuration

The server's settings are fields of config models (`training/config.py`, `training/env_config.py`); the tables
below list them. A setting takes its command-line flag, else its environment variable, else its default. An empty
variable counts as unset. Every value passes the model's validation whatever its source: a value that fails it, such
as a boolean that is not `1`, `true`, `yes`, `on` or their opposites, stops the server at startup with a message. The
server logs the backend's effective values and their sources at startup.

`TINKERCLOUD_DEPLOYMENT=production` refuses to start with a development default; the rows below that say
"Production refuses" name each one. `ENV=production`, the switch's earlier name, refuses to start unless
`TINKERCLOUD_DEPLOYMENT` is set too.

A backend's settings take its variable, or a key of `TINKERCLOUD_BACKEND_OVERRIDES` (a JSON object keyed by the
"Override key" column), which wins over the variable. The `nemo_rl` backend passes a key that is none of its fields
into NeMo RL's `MasterConfig` as a raw override; every other backend refuses an unknown key at startup. The `mlx` and
`fake` backends have no settings.

These variables are read directly, outside the config models:

- `RAY_AUTH_TOKEN_PATH`: the token file Ray reads when `RAY_AUTH_MODE=token`. The deploy writes one per target at
  `/data/ray_auth_token` (mode 600).
- `HF_HOME`: the Hugging Face cache. The deploy sets it to `/data/.cache/huggingface`. The `miles` backend also
  resolves a model id under it, and takes `/data/models` when it is unset (`training/backends/miles/model_setup.py`).
- `NUM_GPUS`, else `SLIME_NUM_GPUS`: the GPU count the server detects; unset, it asks Ray, then `nvidia-smi`
  (`detect_num_gpus` in `training/utils/model_config.py`).
- `TINKERCLOUD_MODEL_ROOT`: the `verl` backend resolves a relative model id to the directory of that name under it.
- `EVO2_RECIPE_DIR`, `EVO2_TOKENIZER_PATH`: where the `megatron_bridge` backend finds the Evo2 recipe and its
  tokenizer (default `/workspace/evo2_megatron` and the recipe's nucleotide tokenizer).

The tables below are generated from the config models: change a field's description in its `config.py`, then run
`python -m training.settings_doc`. `tests/unit/test_settings_doc.py` fails while they differ.

<!-- settings tables: `python -m training.settings_doc` writes from here to the end marker -->

### Deployment-wide

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_DEPLOYMENT` |  | `development` | `production` refuses to start with a development default: the rows that say 'Production refuses' |
| `TINKERCLOUD_ENGINES` |  | unset | The engines the gateway routes to, a JSON list of `{name, backend, gpus, base_models}`: names unique, GPUs disjoint, each base model on one engine, every engine of two or more naming its `base_models`. Unset: one engine of any name, serving every base model |
| `SUPPORTED_MODELS` |  | `[{"model_name": "/data/models/Qwen2.5-0.5B-Instruct_torch_dist", "max_context_length": 512, "supports_lora": true, "model_params": 0.5}]` | List of supported models |
| `TINKERCLOUD_TRUST_REMOTE_CODE_MODELS` |  | `[]` | Model ids or paths, comma-separated and matched exactly as the backend loads them, whose repository code transformers may import (`trust_remote_code`). A model whose config, tokenizer or processor config declares custom code (an `auto_map` at any depth) is refused unless listed. The automodel backend applies the list to its tokenizer loads only |
| `ALLOW_PARTIAL_BATCHES` |  | `false` | Allow forward_backward batches that are not divisible by data-parallel size |
| `SESSION_TIMEOUT_S` |  | `600.0` | Expire sessions with no heartbeat for this many seconds (-1 disables) |
| `SESSION_REAP_INTERVAL_S` |  | `60.0` | How often the session reaper runs, in seconds |

### Server configuration (`server`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TRAINING_HOST` | `--host` | `0.0.0.0` | bind host |
| `TRAINING_PORT` | `--port` | `8000` | bind port |
| `KGATEWAY_LOG_LEVEL` |  | `INFO` | Logging level |
| `KGATEWAY_ACCESS_LOG` |  | `false` | Enable HTTP access logging |
| `DEBUG` |  | `false` | An unexpected error's 500 carries its message |

### Storage configuration (`storage`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `METADATA_DIR` |  | `/data/metadata` | The gateway's engines DB; each engine's futures DB under engines/<name>/. An engine start copies the training-run and checkpoint records an earlier release kept as files there, or, in a one-engine deployment, at the root, into the state server |
| `TINKERCLOUD_CHECKPOINT_BASE` |  | `/data/checkpoints` | Root of every model's checkpoints (one directory per save, `<model>/saves/<id>/<name>/`) and native area (`<model>/native/`) |
| `TINKERCLOUD_STATE_URL` |  | unset | The state server (Valkey) the gateway and every engine connect to; it holds the sessions, samplers, models, training runs and checkpoints, and neither starts without it. `scripts/lib/state_server.sh start <dir>` starts one and prints this value |

### Ray cluster configuration (`ray`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `RAY_ADDRESS` |  | unset | Ray cluster address (RAY_ADDRESS), as ray.init takes it. The deploy's head runs no Ray Client server, so only a driver address (`auto`, `<ip>:<port>`) reaches it |
| `RAY_AUTH_MODE` |  | unset | RAY_AUTH_MODE as Ray reads it; `token` admits only processes holding the deployment's token. Production refuses any other value |
| `RAY_DASHBOARD_URL` |  | unset | Ray dashboard URL for monitoring |
| `RAY_NAMESPACE` |  | `default` | Ray namespace for isolation |

### Authentication configuration (`auth`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKER_API_KEY` |  | `tml-dev-key` | The API keys a request may carry, comma-separated. Production refuses an empty list or one that holds the development key `tml-dev-key` |

### Backend selection and configuration (`backend`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_BACKEND` | `--backend` | `miles` | The training backend: miles, nemo_rl, verl, megatron_bridge, automodel, fake, mlx, torchtitan |
| `TINKERCLOUD_BACKEND_OVERRIDES` |  | `{}` | Backend-specific configuration overrides, a JSON object |

### This process as an engine (`engine`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_ENGINE_NAME` | `--name` | unset | engine name (lowercase letters, digits, underscores); every request and model id carries it |
| `TINKERCLOUD_CONTROL_SOCKET` | `--control-socket` | unset | the gateway's control socket to register with; unset = no gateway |
| `TINKERCLOUD_HEARTBEAT_INTERVAL_S` | `--heartbeat-interval` | `5.0` | seconds between heartbeats |
|  | `--num-gpus` | unset | GPUs the in-process Ray head owns (default: Ray detects) |
|  | `--gpus` | unset | GPU indices this engine states in its registration, e.g. 0,1,2,3 (default: not stated) |
|  | `--ray-temp-dir` | unset | Ray temp dir (default: /tmp/ray-<name>) |
| `TINKERCLOUD_SHUTDOWN_TIMEOUT_S` | `--shutdown-timeout` | `20.0` | seconds shutdown waits for the models' frees and the backend's close together; past it the engine exits and leaves the rest held |

### Gateway process settings (`gateway`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_CONTROL_SOCKET` | `--control-socket` | `/run/tinkercloud/control.sock` | unix socket engines register on |
|  | `--pool` | unset | max connections to one engine, per worker; unset: as many as the engine socket's queue holds (somaxconn) less one, shared by the workers |
|  | `--client` | `aiohttp` | engine-facing HTTP client (httpx: the measurement baseline) |
| `TINKERCLOUD_GATEWAY_WORKERS` | `--workers` | `1` | worker processes |

### Signed download URLs for external weights (`external_weights`)

| Variable | Flag | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_URL_SIGNING_KEY` |  | empty | HMAC key for the signed download URLs of `save_weights_external` exports. Unset: a random key per process, so a URL dies with the process. Production refuses it unset |
| `TINKERCLOUD_EXTERNAL_URL_TTL_S` |  | `3600` | Lifetime of a signed download URL in seconds |
| `TINKERCLOUD_PUBLIC_BASE_URL` |  | unset | Origin to put in signed URLs, e.g. https://tinker.example.com |

### Backend `miles`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_MILES_MULTILORA_SLOTS` | `multilora_slots` | `0` | Adapter slots in the pool; 0 = single-tenant boot |
| `TINKERCLOUD_MILES_TRAIN_GPUS` | `train_gpus` | `0` | Training GPUs in pool mode; 0 = half of the GPUs |
| `TINKERCLOUD_MILES_COBATCH_MAX_SAMPLES` | `cobatch_max_samples` | `0` | Co-batch cap across tenants; 0 = off |
| `TINKERCLOUD_MILES_COBATCH_REORDER` | `cobatch_reorder` | `false` | Reorder co-batched samples by length |
| `TINKERCLOUD_MILES_COBATCH_E0_TOKENS` | `cobatch_e0_tokens` | unset | E0 guard threshold; None = calibration registry |
| `SLIME_TP` | `tp` | unset | Force tensor parallel size after auto-detect |
| `SLIME_DEFAULT_TP` | `default_tp` | unset | Auto-detect override for TP |
| `SLIME_DEFAULT_CP` | `default_cp` | unset | Auto-detect override for CP |
| `SLIME_RLVE_TP` | `rlve_tp` | `2` | TP in RLVE mode |
| `SLIME_RLVE_CP` | `rlve_cp` | `2` | CP in RLVE mode |
| `SLIME_DATA_PAD_MULT` | `data_pad_size_multiplier` | `512` | --data-pad-size-multiplier |
| `SLIME_ADVANTAGE_ESTIMATOR` | `advantage_estimator` | `grpo` | --advantage-estimator |
| `SLIME_EPS_CLIP` | `eps_clip` | `1.0` | --eps-clip; 1.0 = lower bound 0, cannot bind |
| `SLIME_EPS_CLIP_HIGH` | `eps_clip_high` | `1000000.0` | --eps-clip-high; 1e6 cannot bind |
| `SLIME_ENTROPY_COEF` | `entropy_coef` | `0.0` | --entropy-coef |
| `SLIME_SGLANG_DETERMINISTIC` | `sglang_deterministic` | `false` | Boot SGLang with deterministic inference (per-request seeds) |
| `TINKERCLOUD_SGLANG_MAX_CONNECTIONS` | `sglang_max_connections` | unset | Concurrent connections per SGLang router; None = unbounded (router/engine queue) |
| `SLIME_WEIGHT_DECAY` | `weight_decay` | `0.0` | --weight-decay |
| `SLIME_CLIP_GRAD` | `clip_grad` | `0.0` | --clip-grad; 0 = no clipping, the SDK's default |
| `SLIME_NO_OFFLOAD` | `no_offload` | `false` | Drop --colocate/--offload (attribution arm) |
| `SLIME_USE_KL_LOSS` | `use_kl_loss` | `false` | --use-kl-loss (needs a real reference model) |
| `SLIME_KL_LOSS_COEF` | `kl_loss_coef` | `0.1` | --kl-loss-coef |
| `SLIME_LORA_A_INIT` | `lora_a_init` | unset | lora_A_init_method override |
| `SLIME_DYN_BATCH` | `dyn_batch` | `true` | use_dynamic_batch_size |
| `SLIME_MAX_TOKENS_PER_GPU` | `max_tokens_per_gpu` | unset | max_tokens_per_gpu; None = max(8192, max_seq_len) |
| `SLIME_ENABLE_WANDB` | `enable_wandb` | `false` | Slime-side wandb logging when the client sends none |
| `TINKERCLOUD_MILES_DEBUG_TRAIN_ONLY` | `debug_train_only` | `false` | Skip SGLang weight pushes after optim_step |
| `TINKERCLOUD_MILES_GLOBAL_BATCH_SIZE` | `global_batch_size` | `4096` | Megatron --global-batch-size (samples per train step without accumulation) |
| `TINKERCLOUD_MILES_MAX_SEQ_LEN` | `max_seq_len` | `2048` | Sequence length for parallelism auto-detect and token budgets |

### Backend `nemo_rl`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_MAX_SEQ_LEN_CAP` | `max_seq_len_cap` | `32768` | Ceiling when sizing max_seq_len up to the model's context |
| `NEMORL_MAX_SEQ_LEN` | `max_seq_len` | unset | Sequence length to size for; None = the model's context, capped by max_seq_len_cap |
| `NEMORL_DEBUG_TRAIN_ONLY` | `debug_train_only` | `false` | No inference engine and no reference model; steps never refit |
| `NEMORL_STALENESS_K` | `staleness_k` | `0` | Refit-elision bound: defer the engine refit while latest - synced <= k; 0 = refit every step |
| `NEMORL_DEFAULT_TP` | `default_tp` | unset | Force tensor parallel size |
| `NEMORL_TRAIN_MBS` | `train_mbs` | `1` | Static micro-batch size when dynamic batching is off |
| `NEMORL_TRAIN_MB_TOKENS` | `train_mb_tokens` | unset | Dynamic-batch token budget; 0 disables; None = min(max_seq_len, 8192) |
| `NEMORL_MEGATRON` | `megatron` | `false` | Use the Megatron worker instead of DTensor |
| `NEMORL_MEGATRON_A_INIT` | `megatron_a_init` | `xavier` | Megatron LoRA A init method |
| `NEMORL_MEGATRON_PRECISION_AWARE` | `megatron_precision_aware` | `true` | use_precision_aware_optimizer |
| `NEMORL_MEGATRON_EP` | `megatron_ep` | `1` | Megatron expert_model_parallel_size; > 1 needs a model with experts |
| `NEMORL_MEGATRON_RECOMPUTE` | `megatron_recompute` | `false` | Megatron full activation recompute, one layer at a time (NeMo RL's uniform method) |
| `NEMORL_MEGATRON_ALLOC_CONF` | `megatron_alloc_conf` | unset | PYTORCH_CUDA_ALLOC_CONF for the Megatron workers (e.g. expandable_segments:True); None = the server's environment, else the raylet's; sampler=megatron refuses expandable_segments:True |
| `NEMORL_MEGATRON_LOGPROB_CHUNK_SIZE` | `megatron_logprob_chunk_size` | unset | Megatron logprobs over sequence chunks of this many tokens, fp32 per chunk; None = the whole sequence at once |
| `NEMORL_STEP_ROW_CAP` | `step_row_cap` | `1048576` | Most rows one optimizer step trains (the split train API's gbs), rounded down to DP x MBS; a forward_backward past it is refused |
| `NRL_REFIT_BUFFER_MEMORY_RATIO` | `refit_buffer_memory_ratio` | `0.3` | Share of free GPU memory for the IPC refit buffer |
| `TINKERCLOUD_VLLM_MAX_CONNECTIONS` | `vllm_max_connections` | unset | Concurrent connections per vLLM worker server; None = unbounded (engine queue) |
| `NEMORL_VLLM_MAX_LOGPROBS` | `vllm_max_logprobs` | `20` | vLLM max_logprobs: cap on topk_sample_logprobs / topk_prompt_logprobs per request |
| `NEMORL_VLLM_GPU_MEMORY_UTILIZATION` | `vllm_gpu_memory_utilization` | `0.6` | Share of each GPU's memory vLLM takes for weights and KV cache; colocated, the Megatron worker's frozen weights stay on the GPU beside it |
| `NEMORL_SAMPLER` | `sampler` | `vllm` | Engine that samples. megatron: Megatron's own, on the trainer's GPUs; with megatron_batch_invariant, at temperature 1 without top-p or top-k a sampled logprob has the trainer's bits; serves text requests only (of a vision-language checkpoint, the language model alone), no stop strings and no top-k logprobs; needs megatron=True |
| `NEMORL_MEGATRON_BATCH_INVARIANT` | `megatron_batch_invariant` | `true` | sampler=megatron: training and sampling run the batch-invariant kernels, which give a sampled logprob the trainer's bits. An operator turns it off to measure what those kernels cost on a new model: the sampler's other settings (FlashAttention 4, lengths in multiples of 64) stay; the bits may then differ, and a model with Gated DeltaNet layers takes no prompt longer than one engine step. Such a model gets 256 request slots, sized on Qwen3.5-9B, the largest model it ran on; their memory comes out of megatron_kv_cache_gb |
| `NEMORL_MEGATRON_KV_CACHE_GB` | `megatron_kv_cache_gb` | `10` | KV cache of the megatron sampler on each GPU, in GiB; a large model needs less: Qwen3-30B-A3B on four 80 GB GPUs ran out of memory at 10, and in one of three long runs at 6 |
| `NEMORL_COLOCATED` | `colocated` | `true` | vLLM shares the training GPUs; False = separate inference GPUs |
| `NEMORL_INFERENCE_GPUS` | `inference_gpus` | unset | GPUs vLLM owns when colocated=False, taken from num_gpus |
| `NEMORL_INFERENCE_TP` | `inference_tp` | unset | vLLM tensor parallel size (pipeline 1); None = the trainer's TP and PP when colocated, 1 when colocated=False; split leaders = inference_gpus / TP |

### Backend `verl`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `TINKERCLOUD_VERL_MODELS_PER_GPU` | `models_per_gpu` | `1` | Models resident on each GPU at once (a student and its teachers); every model keeps its weights there, so the limit is GPU memory |
| `TINKERCLOUD_VERL_MAX_SEQ_LEN` | `max_seq_len` | `2048` | Rollout prompt_length and token budgets |

### Backend `megatron_bridge`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `MEGATRON_BRIDGE_BASE_CKPT_DIR` | `base_ckpt_dir` | unset | Evo2 base checkpoint dir; None = the model's base_model path |
| `MEGATRON_BRIDGE_TOKENIZER_PATH` | `tokenizer_path` | unset | Tokenizer dir; None = the recipe default |
| `MEGATRON_BRIDGE_TRAIN_JSONL` | `train_jsonl` | unset | Recipe train split (recipe-internal eval only) |
| `MEGATRON_BRIDGE_VAL_JSONL` | `val_jsonl` | unset | Recipe validation split |
| `MEGATRON_BRIDGE_TEST_JSONL` | `test_jsonl` | unset | Recipe test split |
| `MEGATRON_BRIDGE_RESULT_DIR` | `result_dir` | unset | Recipe result dir; None = the model's native_root |
| `MEGATRON_BRIDGE_MODEL_SIZE` | `model_size` | `evo2_1b_base` | Evo2 size preset |
| `MEGATRON_BRIDGE_SEQ_LENGTH` | `seq_length` | `1024` | Classifier and backbone sequence length |
| `MEGATRON_BRIDGE_POOL` | `pool` | `mean` | Sequence pooling for the head |
| `MEGATRON_BRIDGE_CLASSIFIER_DROPOUT` | `classifier_dropout` | `0.1` | The recipe's classifier_dropout: dropout of the classification head |
| `MEGATRON_BRIDGE_LR` | `lr` | `0.0005` | The recipe's peak learning rate |
| `MEGATRON_BRIDGE_MIN_LR` | `min_lr` | `5e-05` | The recipe's min_lr: the floor of its learning-rate schedule |
| `MEGATRON_BRIDGE_WARMUP_ITERS` | `warmup_iters` | `30` | The recipe's warmup_iters |
| `MEGATRON_BRIDGE_TRAIN_ITERS` | `train_iters` | `1000` | The recipe's train_iters: the length of its learning-rate schedule |
| `MEGATRON_BRIDGE_GLOBAL_BATCH_SIZE` | `global_batch_size` | `32` | The recipe's global_batch_size |
| `MEGATRON_BRIDGE_MICRO_BATCH_SIZE` | `micro_batch_size` | `8` | The recipe's micro_batch_size |

### Backend `automodel`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `AUTOMODEL_TRAIN_GPUS` | `train_gpus` | required | FSDP2 ranks (one GPU each) per training group |
| `AUTOMODEL_MAX_LORAS` | `max_loras` | required | vLLM --max-loras: adapters resident on the GPU at once |
| `AUTOMODEL_MAX_LORA_RANK` | `max_lora_rank` | required | vLLM --max-lora-rank; create_model refuses a larger LoRA rank |
| `AUTOMODEL_MAX_CPU_LORAS` | `max_cpu_loras` | required | vLLM --max-cpu-loras: adapters cached in host memory |
| `AUTOMODEL_MICRO_BATCH_ROWS` | `micro_batch_rows` | required | rows per forward/backward on a rank; a row count, not a token budget, so every rank runs the same number of steps |
| `AUTOMODEL_ACTIVATION_CHECKPOINTING` | `activation_checkpointing` | required | recompute each decoder layer's activations in backward (Automodel's full activation checkpointing) instead of holding them: a long row's activations fill a rank's GPU; the cost is one extra forward pass per step |

### Backend `torchtitan`

| Variable | Override key | Default | Meaning |
|---|---|---|---|
| `TORCHTITAN_TRAIN_GPUS` | `train_gpus` | required | FSDP ranks (one GPU each) of every model |
| `TORCHTITAN_PASS_TOKENS` | `pass_tokens` | required | most tokens one rank takes in one pass; a request that needs more on a rank is refused |

<!-- settings tables end -->
