"""
NeMo RL argument builder — maps HuggingFace model config + Tinker
create_model args to NeMo RL PolicyConfig dict.

Returns (config_dict, hf_path) similar to MilesArgumentBuilder.
"""
import logging
import os
from typing import Any, Dict, Optional

from ..base import ArgumentBuilder
from ..common.lora import lora_modules, text_config
from .config import NemoRLConfig
from ...utils.model_config import derive_max_seq_len, detect_num_gpus, is_vlm_config, read_raw_hf_config
from .loss_config import NO_GRAD_CLIP, TINKER_PG_LOSS_DEFAULTS

logger = logging.getLogger(__name__)

# Default upper bound on the model-derived sequence length. Sizing the policy
# and vLLM engine to a model's *full* native context (often 128K+) would waste
# KV-cache/activation memory, so we cap the auto-derived value here. Operators
# can raise it (Explicit Configuration) for long-context runs.

# HF config attributes that report a model's max context window, in priority order.
class NemoRLArgumentBuilder(ArgumentBuilder):
    """Builds NeMo RL PolicyConfig + loss config from Tinker API parameters."""

    def __init__(self, overrides: Optional[Dict[str, Any]] = None,
                 config: Optional[NemoRLConfig] = None):
        self.overrides = overrides or {}  # raw MasterConfig deep-merge overrides
        self.cfg = config or NemoRLConfig.from_env()

    def build_args(
        self,
        base_model: str,
        num_gpus: int = 0,  # 0 = auto-detect
        lora_config: Optional[Dict[str, Any]] = None,
        parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None,
        rollout_config: Optional[Dict[str, Any]] = None,
        checkpoint_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """
        Build NeMo RL config from Tinker API parameters.

        Returns:
            Tuple of (config_dict, hf_path) where config_dict contains:
            - "policy": PolicyConfig dict
            - "loss_fn": ClippedPGLossConfig dict
            - "cluster": cluster config (bundle_ct_per_node_list, etc.)
        """
        if num_gpus <= 0:
            num_gpus = detect_num_gpus()
            logger.info("Auto-detected %d GPUs for NeMo RL config", num_gpus)

        debug_train_only = self.cfg.debug_train_only
        hf_path = base_model

        # The model's own config.json is the single source for its context
        # window (D17): NEMORL_MAX_SEQ_LEN overrides, TINKERCLOUD_MAX_SEQ_LEN_CAP
        # caps. A config that declares no context length is an error, not 2048.
        raw_config = read_raw_hf_config(hf_path)
        max_seq_len = derive_max_seq_len(raw_config, self.cfg.max_seq_len_cap, self.cfg.max_seq_len)
        logger.info(
            "max_seq_len=%d (%s)", max_seq_len,
            "NEMORL_MAX_SEQ_LEN" if self.cfg.max_seq_len is not None
            else f"model context capped at {self.cfg.max_seq_len_cap}",
        )

        # A VLM declares its vision tower in the config already read above.
        is_vlm = is_vlm_config(raw_config)
        # the Megatron engine takes text requests only, so with it the language model alone is built
        text_only = is_vlm and self.cfg.sampler == "megatron"
        if is_vlm:
            logger.info("VLM detected: %s — enforcing sequence_packing=False, cp_size=1", hf_path)

        # specs/021: with colocated=False vLLM owns `inference_gpus` of the
        # client's num_gpus and the trainer gets the rest; the train DP is
        # NeMo RL's to compute from the train cluster (handle.train_dp), not
        # this builder's, so one number governs sharding and padding.
        inference_gpus = self.cfg.inference_gpu_count
        train_gpus = num_gpus - inference_gpus
        if train_gpus <= 0:
            raise ValueError(
                f"num_gpus={num_gpus} leaves {train_gpus} training GPU(s) after "
                f"inference_gpus={inference_gpus} (NEMORL_INFERENCE_GPUS)"
            )

        tp_size = 1
        pp_size = 1
        cp_size = 1
        if parallelism:
            # ParallelismConfig (models/requests.py) sends *_size keys; the
            # bare spellings are kept for backward compat. Reading only the
            # bare ones silently dropped every declared TP/PP (specs/009).
            tp_size = parallelism.get(
                "tensor_parallel_size", parallelism.get("tensor_parallel", 1)
            )
            pp_size = parallelism.get(
                "pipeline_parallel_size", parallelism.get("pipeline_parallel", 1)
            )
            cp_size = parallelism.get(
                "context_parallel_size", parallelism.get("context_parallel", 1)
            )
        # Explicit env override, mirroring miles' SLIME_DEFAULT_TP.
        env_tp = self.cfg.default_tp
        if env_tp:
            tp_size = env_tp
            logger.info("Using configured TP override: TP=%d", tp_size)
        if parallelism or env_tp:
            if is_vlm and cp_size > 1:
                logger.warning(
                    "VLM models require cp_size=1 (NeMo RL workers assert empty "
                    "multimodal_kwargs when CP > 1). Overriding cp_size=%d -> 1.",
                    cp_size,
                )
                cp_size = 1
        model_parallel = tp_size * pp_size * cp_size
        if train_gpus % model_parallel != 0:
            raise ValueError(
                f"{train_gpus} training GPU(s) not divisible by "
                f"TP*PP*CP={model_parallel} (tp={tp_size}, pp={pp_size}, cp={cp_size})"
            )
        vllm_tp, vllm_pp = self.cfg.vllm_layout(tp_size, pp_size)
        if self.cfg.colocated and train_gpus % (vllm_tp * vllm_pp) != 0:
            raise ValueError(f"{train_gpus} GPU(s) not divisible by vLLM TP*PP={vllm_tp * vllm_pp} "
                             f"(NEMORL_INFERENCE_TP={self.cfg.inference_tp})")

        # Micro-batches: MBS=1 (the old default) is a measured perf bug at
        # scale (specs/013 A5: 128 sequential single-sequence micro-batches
        # at global-pad width, 5.6x padding inflation, 103 s/step at 8B/TP2).
        # Default is NeMo RL dynamic batching (length-sorted, token-budgeted,
        # per-micro-batch length trim). The budget is a MEMORY constant, not
        # max_seq_len: activations run ~9 MB/token at 8B/TP2 without
        # checkpointing, so a budget that tracks a 32k context packs 32k-token
        # micro-batches and OOMs an H200 (measured, A5 sweep). 8192 tokens
        # (~74 GB at 8B/TP2) is the validated default; the backend raises it
        # per-batch to the longest actual sample before each train/logprob
        # call (backend._ensure_dyn_mb_budget), so a long sample degrades to
        # exactly the old MBS=1 worst case instead of tripping NeMo RL's
        # sample-exceeds-budget assert.
        # NEMORL_TRAIN_MB_TOKENS: override base budget; 0 disables dynamic
        # batching; NEMORL_TRAIN_MBS then sets the static micro-batch size.
        # The backend opens each optimizer step with its own gbs (the step's
        # row cap), so the config value is only NeMo RL's shape check: the
        # smallest batch the DP layout admits.
        train_micro_batch_size = self.cfg.train_mbs
        train_global_batch_size = train_micro_batch_size * (train_gpus // model_parallel)
        dyn_env = self.cfg.train_mb_tokens
        # A model that takes images keeps the static path: dynamic batching's
        # slice/truncate is unvalidated against multimodal kwargs (same conservatism
        # as the sequence_packing/cp guards above).
        dyn_default = 0 if is_vlm and not text_only else min(max_seq_len, 8192)
        dyn_mb_tokens = dyn_env if dyn_env is not None else dyn_default
        dynamic_batching_cfg = (
            {
                "enabled": True,
                "train_mb_tokens": dyn_mb_tokens,
                "logprob_mb_tokens": dyn_mb_tokens,
                "sequence_length_round": 64,
            }
            if dyn_mb_tokens > 0
            else {"enabled": False}
        )

        # Policy config (maps to NeMo RL PolicyConfig TypedDict)
        policy_config = {
            "model_name": base_model,
            "tokenizer": {
                "name": base_model,
            },
            "train_global_batch_size": train_global_batch_size,
            "train_micro_batch_size": train_micro_batch_size,
            "logprob_batch_size": train_micro_batch_size,
            "precision": "bfloat16",
            "max_total_sequence_length": max_seq_len,
            "make_sequence_length_divisible_by": 1,
            # AdamParams.grad_clip_norm defaults to 0 (off); NeMo RL bakes the
            # clip at model creation, so the default must be the API's default.
            # A bound that cannot bind, not None: with None the worker skips the
            # norm entirely and reports grad_norm 0.0, an observation key.
            "max_grad_norm": NO_GRAD_CLIP,
            "offload_optimizer_for_logprob": False,
            # Read by the Megatron worker only: its optimizer state leaves the GPU for the refit.
            "offload_optimizer_for_refit": True,
            # Read by NeMo RL's weight synchronizer factory, which this backend does not call: the
            # backend offloads the policy itself before a refit.
            "offload_policy_before_refit": False,
            "automodel_cfg": {
                "enabled": True,
                # The worker's checkpoint format, read when the Policy is built. "false": no consolidated
                # HF export at a save (the backend exports the adapter itself).
                "checkpoint": {
                    "model_save_format": "safetensors",
                    "save_consolidated": "false",
                    **(checkpoint_config or {}),
                },
                "cpu_offload": False,
                "sequence_parallel": False,
                "activation_checkpointing": False,
                "tensor_parallel_size": tp_size,
                "context_parallel_size": cp_size,
                "pipeline_parallel_size": 1,
                "custom_parallel_plan": None,
            },
            "megatron_cfg": {
                "enabled": False,
            },
            "dynamic_batching": dynamic_batching_cfg,
            "sequence_packing": {
                "enabled": False,
            },
            # Generation config (colocated by default; specs/021 split otherwise)
            "generation": {
                "backend": "vllm",
                # How a LoRA reaches the engine at a refit. "native" (vLLM applies the adapter) is refused
                # with the async engine and for a Megatron LoRA, so the trainer merges it into the weights.
                "lora_refit_mode": "merged",
                "max_new_tokens": max_seq_len,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": None,
                # NeMo RL's validation sampling profile, required keys of its VllmConfig. Its chat routes
                # compare a request with it; this backend samples through routes that take each request's own.
                "val_temperature": 1.0,
                "val_top_p": 1.0,
                "val_top_k": None,
                "stop_token_ids": None,
                "stop_strings": None,
                "vllm_cfg": {
                    # Per-request HTTP sampling (specs/019, D15): the async
                    # engine serves /tinkercloud/v1/generate from each DP leader.
                    "async_engine": True,
                    "expose_http_server": True,
                    "precision": "bfloat16",
                    "kv_cache_dtype": "auto",
                    "tensor_parallel_size": vllm_tp,
                    "pipeline_parallel_size": vllm_pp,
                    "expert_parallel_size": 1,
                    "gpu_memory_utilization": self.cfg.vllm_gpu_memory_utilization,
                    "max_model_len": max_seq_len,
                    "enforce_eager": False,
                    "use_deep_gemm": False,
                    "num_last_layers_in_bf16": 0,
                    "num_first_layers_in_bf16": 0,
                    "enable_vllm_metrics_logger": False,
                    "vllm_metrics_logger_interval": 0.5,
                },
                # top-k logprobs per position the engine will compute; the
                # service refuses a larger request (handle.max_topk_logprobs)
                "vllm_kwargs": {"max_logprobs": self.cfg.vllm_max_logprobs},
                "colocated": {
                    "enabled": self.cfg.colocated,
                    "resources": {
                        "gpus_per_node": inference_gpus or None,
                        "num_nodes": 1 if inference_gpus else None,
                    },
                },
            },
            # Optimizer. Betas/eps match the Tinker AdamParams contract defaults
            # (beta2=0.95) — the client sends AdamParams per optim_step but the
            # worker only exposes a learning-rate setter, so betas/eps are fixed
            # at creation (P4; mismatches warned in backend.apply_optimizer_step).
            "optimizer": {
                "name": "torch.optim.AdamW",
                "kwargs": {
                    "lr": 5.0e-6,
                    "weight_decay": 0.0,
                    "betas": [0.9, 0.95],
                    "eps": 1.0e-8,
                    "foreach": False,
                    "fused": False,
                },
            },
        }

        # The client's declared seed. The DTensor worker builds the model and
        # applies LoRA under torch's process-global RNG and never seeds it, so
        # without this two creations at the same seed start from different
        # weights -- measured: pre-step sum-logprobs -887.7514 / -887.3088 /
        # -887.2706 for one seed (specs/014-gate-suite §THE nemo_rl PEER PROBE).
        # Carried as config rather than an env var so it is per-model and does
        # not race between concurrent creates. The worker must read it; see
        # probes/fix_nemorl_seed.py for the engine-side half.
        if lora_config and lora_config.get("seed") is not None:
            policy_config["seed"] = int(lora_config["seed"])

        # The Megatron path names its own targets (_megatron_lora_targets) and replaces automodel_cfg below.
        if lora_config and lora_config.get("rank", 0) > 0 and not self.cfg.megatron:
            # the modules train_attn and train_mlp name on this model (common/lora.py), as "*.name" patterns
            target_modules = [f"*.{m}" for m in lora_modules(lora_config["train_attn"], lora_config["train_mlp"],
                                                              raw_config)]
            policy_config["automodel_cfg"]["lora_cfg"] = {
                "enabled": True,
                "dim": lora_config.get("rank", 8),
                "alpha": lora_config.get("alpha") or lora_config.get("rank", 8),
                "dropout": lora_config.get("dropout", 0.0),
                "dropout_position": "pre",
                "target_modules": target_modules,
                "exclude_modules": [],
                "lora_A_init": "kaiming",
                # Read unconditionally by the TP>1 worker path
                # (automodel/setup.py asserts `not use_triton`). False is
                # PeftConfig.from_dict's default for a missing key, so this
                # pins the kernel choice every banked run already used;
                # triton LoRA is TP-incompatible upstream anyway.
                "use_triton": False,
            }
        else:
            policy_config["automodel_cfg"]["lora_cfg"] = {"enabled": False}

        # E2 arm (specs/013 round-6): lower the same declaration onto NeMo RL's
        # Megatron path — LoRA attaches to the FUSED linear_qkv/linear_fc1
        # modules, the other side of the lowering partition. Explicit opt-in
        # (NEMORL_MEGATRON=1); default path is unchanged. The client's lr
        # reaches the optimizer before every step through the worker's
        # set_learning_rate, which holds for that step: the scheduler is constant
        # with no warmup and its lr is a placeholder, as on the DTensor path.
        num_experts = _num_experts(raw_config)
        if self.cfg.megatron_ep > 1:
            if not self.cfg.megatron:
                raise ValueError("NEMORL_MEGATRON_EP > 1 needs the Megatron worker (NEMORL_MEGATRON=1)")
            if num_experts == 0 or num_experts % self.cfg.megatron_ep:
                raise ValueError(f"NEMORL_MEGATRON_EP={self.cfg.megatron_ep} does not divide the "
                                 f"model's {num_experts} experts")
        if not self.cfg.megatron and (self.cfg.megatron_recompute or self.cfg.megatron_logprob_chunk_size
                                      or self.cfg.megatron_alloc_conf):
            raise ValueError("NEMORL_MEGATRON_RECOMPUTE, NEMORL_MEGATRON_LOGPROB_CHUNK_SIZE and "
                             "NEMORL_MEGATRON_ALLOC_CONF need the Megatron worker (NEMORL_MEGATRON=1)")
        if self.cfg.megatron:
            policy_config["automodel_cfg"] = {"enabled": False}
            # NeMo RL chunks only logits that are still bf16 (policy/__init__.py: defer_fp32_logits)
            policy_config["logprob_chunk_size"] = self.cfg.megatron_logprob_chunk_size
            if lora_config and lora_config.get("rank", 0) > 0:
                meg_peft = {
                    "enabled": True,
                    # Megatron module names: qkv and gate/up are fused — the
                    # lowering under test. Targets follow the SDK's LoRA flags.
                    "target_modules": _megatron_lora_targets(lora_config, raw_config),
                    "exclude_modules": [],
                    # Tinker's shared-outer expert LoRA (cookbook hyperparam_utils
                    # get_lora_param_count): one hidden-side factor shared across
                    # experts, separate gate and up; matches nothing on a dense model.
                    "experts_shared_outer_loras": True,
                    "experts_shared_outer_separate_gate_up": True,
                    # Tinker's attention LoRA: separate q, k, v adapters on the fused
                    # linear_qkv (the attention term of the cookbook's
                    # hyperparam_utils.get_lora_param_count decodes to four adapters)
                    "split_qkv_adapters": True,
                    "dim": lora_config.get("rank", 8),
                    "alpha": lora_config.get("alpha") or lora_config.get("rank", 8),
                    "dropout": lora_config.get("dropout", 0.0),
                    "dropout_position": "post",
                    "lora_A_init_method": self.cfg.megatron_a_init,
                    "lora_B_init_method": "zero",
                    "a2a_experimental": False,
                    "lora_dtype": None,
                }
            else:
                meg_peft = {"enabled": False}
            policy_config["megatron_cfg"] = {
                "enabled": True,
                "empty_unused_memory_level": 1,
                # full granularity: NeMo RL then recomputes uniformly, one layer at a time
                "activation_checkpointing": self.cfg.megatron_recompute,
                "recompute_granularity": "full",
                # NeMo RL 0.7 reads these unconditionally; values are its
                # examples/configs/sft.yaml defaults (all off or inert here)
                "recompute_modules": None,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
                "use_linear_ce_fusion_loss": False,
                "linear_ce_fusion_chunk_size": 256,
                "force_reconvert_from_hf": False,
                # NeMo RL passes these to each Megatron worker (lm_policy.py)
                "env_vars": ({"PYTORCH_CUDA_ALLOC_CONF": self.cfg.megatron_alloc_conf}
                             if self.cfg.megatron_alloc_conf is not None else {}),
                "fp8_cfg": {"enabled": False, "fp8": "e4m3", "fp8_recipe": "blockwise", "fp8_param": False},
                "tensor_model_parallel_size": tp_size,
                "expert_tensor_parallel_size": 1,  # the separate gate/up adapter raises otherwise
                "expert_model_parallel_size": self.cfg.megatron_ep,
                "pipeline_model_parallel_size": pp_size,
                "num_layers_in_first_pipeline_stage": None,
                "num_layers_in_last_pipeline_stage": None,
                "context_parallel_size": cp_size,
                "pipeline_dtype": "bfloat16",
                "sequence_parallel": False,
                "freeze_moe_router": False,  # ValueError with PEFT; LoRA freezes the router anyway
                "moe_router_dtype": "fp64",
                "moe_router_load_balancing_type": "none",
                "moe_router_bias_update_rate": 0.0,
                # NeMo RL assigns these over the bridge's provider: a model with
                # experts keeps the gpt-oss provider's (gpt_oss_bridge.py:69-70);
                # unverified for the other MoE families _num_experts recognises
                "moe_permute_fusion": num_experts > 0,
                "moe_enable_deepep": False,
                "moe_token_dispatcher_type": "alltoall" if num_experts else "allgather",
                "moe_shared_expert_overlap": False,
                "moe_per_layer_logging": False,
                "apply_rope_fusion": True,
                "bias_activation_fusion": True,
                "defer_fp32_logits": self.cfg.megatron_logprob_chunk_size is not None,
                # Megatron-LM's scheduler takes its decay horizon from it when
                # lr_decay_iters is None (training/config/container.py) and needs it > 0;
                # the constant schedule here makes the value itself inert
                "train_iters": 1_000_000,
                "peft": meg_peft,
                "optimizer": {
                    "optimizer": "adam",
                    "lr": 5.0e-6,
                    "min_lr": 0.0,
                    "weight_decay": 0.0,
                    "bf16": True,
                    "fp16": False,
                    "params_dtype": "float32",
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.95,
                    "adam_eps": 1.0e-8,
                    "sgd_momentum": 0.9,
                    "use_distributed_optimizer": True,
                    "use_precision_aware_optimizer": self.cfg.megatron_precision_aware,
                    # Read unconditionally by the pod's nemo-rl rev
                    # (validate_and_set_config), absent from the older
                    # RL submodule checkout — supply both.
                    "optimizer_cpu_offload": False,
                    "optimizer_offload_fraction": 0.0,
                    "clip_grad": NO_GRAD_CLIP,  # the API's default: no clipping
                },
                "scheduler": {
                    "start_weight_decay": 0.0,
                    "end_weight_decay": 0.0,
                    "weight_decay_incr_style": "constant",
                    "lr_decay_style": "constant",
                    "lr_decay_iters": None,
                    "lr_warmup_iters": 0,
                    "lr_warmup_init": 0.0,
                },
                "distributed_data_parallel_config": {
                    "grad_reduce_in_fp32": False,
                    "overlap_grad_reduce": True,
                    "overlap_param_gather": True,
                    "use_custom_fsdp": False,
                    "data_parallel_sharding_strategy": "optim_grads_params",
                },
            }

        if self.cfg.sampler == "megatron":
            uncounted = [] if num_experts else [k for k, v in {**raw_config, **text_config(raw_config)}.items() if "expert" in k and v]
            if uncounted:
                raise ValueError(f"sampler=megatron cannot set up {base_model!r}: its config.json declares experts "
                                 f"({', '.join(uncounted)}) but no top-level num_experts or num_local_experts")
            _sample_on_megatron(policy_config, max_seq_len, num_experts, self.cfg.megatron_kv_cache_gb,
                                self.cfg.megatron_batch_invariant)
            if text_only:
                policy_config["hf_config_overrides"] = {"text_only": True}
            if num_experts and self.cfg.megatron_logprob_chunk_size is not None:
                # such a model samples on a second model, and no run compared the two with a chunk size
                raise ValueError("sampler=megatron takes megatron_logprob_chunk_size for a dense model only, and "
                                 f"{base_model!r} has experts")
            # config.json names each layer's kind, as common/lora.py reads it; a dense Llama or Qwen config
            # declares none
            if "linear_attention" in text_config(raw_config).get("layer_types", ()):
                if num_experts:   # no run sampled such layers on the second model that experts get
                    raise ValueError(f"sampler=megatron serves Gated DeltaNet layers on a dense model only, and "
                                     f"{base_model!r} has experts")
                _serve_gated_delta_net(policy_config, self.cfg.megatron_batch_invariant)
        elif num_experts:
            # vLLM 0.20's default MoE backend does not take a refit
            # (NeMo RL recipes/llm/grpo-gptoss-20b-8n8g-megatron.yaml)
            policy_config["generation"]["vllm_kwargs"]["moe_backend"] = "triton"

        # Loss function config: Tinker's importance_sampling (no clip, no KL);
        # the ppo and cispo paths swap in the client's clip bounds per call.
        loss_fn_config = dict(TINKER_PG_LOSS_DEFAULTS)

        if rl_config:
            if "kl_penalty_coef" in rl_config:
                loss_fn_config["reference_policy_kl_penalty"] = rl_config["kl_penalty_coef"]
            if "eps_clip" in rl_config:
                loss_fn_config["ratio_clip_min"] = rl_config["eps_clip"]
                loss_fn_config["ratio_clip_max"] = rl_config["eps_clip"]

        # One Ray virtual cluster for the trainer; a second for vLLM when the
        # GPUs are split (NeMo RL's non-colocated layout, grpo.py setup).
        cluster_config = {
            "bundle_ct_per_node_list": [train_gpus],
            "num_gpus_per_node": train_gpus,
            "max_colocated_worker_groups": 2 if self.cfg.colocated else 1,
            "inference": (
                {"bundle_ct_per_node_list": [inference_gpus], "num_gpus_per_node": inference_gpus}
                if inference_gpus else None
            ),
        }


        config_dict = {
            "policy": policy_config,
            "loss_fn": loss_fn_config,
            "cluster": cluster_config,
            "num_gpus": num_gpus,
            "debug_train_only": debug_train_only,
        }

        if self.overrides:
            _deep_merge(config_dict, self.overrides)
            if _text_only_override(config_dict["policy"]) is not text_only:
                # the batching above and the backend's image handling follow the sampler's choice
                raise ValueError("policy.hf_config_overrides.text_only is the sampler's to set (megatron: the "
                                 "language model alone; vllm: the whole checkpoint), not an override's")
        if config_dict["policy"]["sequence_packing"]["enabled"]:
            # the backend shards a forward_backward for static or dynamic batching only
            # (backend._train_microbatch) and reads one row output per row it sent
            raise ValueError("sequence_packing cannot be enabled: a forward_backward is sharded "
                             "for static or dynamic batching only")
        if not debug_train_only and config_dict["policy"]["generation"]["backend"] == "megatron":
            # a worker whose env_vars lack the key gets this process's value (NeMo RL worker_groups.py); one that only
            # the raylet has is not seen here, and fails in the workers
            alloc_conf = config_dict["policy"]["megatron_cfg"]["env_vars"].get(
                "PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
            if "expandable_segments:true" in alloc_conf.lower():
                raise ValueError(f"sampler=megatron does not run under PYTORCH_CUDA_ALLOC_CONF={alloc_conf} "
                                 "(megatron_alloc_conf, else the server's environment): torch_memory_saver, which "
                                 "holds the engine's KV cache, refuses expandable segments")
        # Read from the built config: the overrides may set either key. A policy with no
        # seed key is unseeded (no seed requested), which every worker serves.
        seed = config_dict["policy"].get("seed")
        if config_dict["policy"]["megatron_cfg"]["enabled"] and seed is not None and seed <= 0:
            # Megatron-Bridge's RNG setup asserts a positive seed (training/initialize.py _set_random_seed)
            raise ValueError(f"seed {seed} is not served on the NeMo RL Megatron worker: it needs a seed above 0")

        logger.info(
            "NeMo RL config built: model=%s, num_gpus=%d (train %d, inference %d), "
            "tp=%d, gbs=%d, mbs=%d",
            base_model, num_gpus, train_gpus, inference_gpus, tp_size,
            train_global_batch_size, train_micro_batch_size,
        )

        return config_dict, hf_path


def builds_language_model_alone(policy_config: Dict[str, Any]) -> bool:
    """Whether the model of this policy config is a vision-language checkpoint built without its vision tower:
    the builder wrote `text_only` into its hf_config_overrides, a key most configs do not have."""
    return _text_only_override(policy_config) is True


def _text_only_override(policy_config: Dict[str, Any]) -> Any:
    """The `text_only` the model is built with, False when nothing sets it. NeMo RL reads an absent or None
    hf_config_overrides as no override, and the bridge takes any truthy `text_only`."""
    return (policy_config.get("hf_config_overrides") or {}).get("text_only", False)


def _sample_on_megatron(policy_config: Dict[str, Any], max_seq_len: int, num_experts: int, kv_cache_gb: int,
                        batch_invariant: bool) -> None:
    """Megatron's engine samples. With `batch_invariant`, training and sampling run the same batch-invariant
    kernels, so a sampled logprob has the bits the trainer computes; without, only those kernels' keys are left
    out (the attention backend, the expert permutation and the length multiple stay), and the bits may differ.
    A dense model samples on the trainer's own weights. A model with experts gets a second
    copy for inference: the training model's expert dispatcher cannot run in a CUDA graph."""
    megatron = policy_config["megatron_cfg"]
    if num_experts and megatron["tensor_model_parallel_size"] > 1:
        raise ValueError("sampler=megatron serves a model with experts at tensor_parallel_size=1 only: "
                         "the expert layers for inference take no LoRA above it")
    megatron.update(attention_backend="flash", flash_attention_version=4, moe_permute_fusion=False)
    if batch_invariant:
        megatron.update(batch_invariant_mode=True, batch_invariant_backend="te_native",
                        batch_invariant_collective="ordered")
        megatron["env_vars"] = {**megatron["env_vars"], "CUBLASLT_WORKSPACE_SIZE": "0"}
    policy_config["make_sequence_length_divisible_by"] = 64
    generation = policy_config["generation"]
    del generation["vllm_cfg"], generation["vllm_kwargs"]
    generation.update(backend="megatron", ignore_eos=False, refit_transport="mcore" if num_experts else None)
    generation["mcore_generation_config"] = {
        "expose_http_server": True, "parsers": [], "max_model_len": max_seq_len,
        "buffer_size_gb": kv_cache_gb, "block_size_tokens": 256, "max_tokens": 2048 if num_experts else 8192,
        "max_requests": 1024,   # unset, it grows with the KV cache and may not pass max_tokens
        # a prompt, or an evicted request's prompt and tokens, may be longer than one step's max_tokens
        "kv_cache_management_mode": "recompute", "enable_chunked_prefill": True, "enable_prefix_caching": False,
        "num_cuda_graphs": -1, "cuda_graph_impl": "local", "inference_cuda_graph_scope": "block",
        "use_cuda_graphs_for_non_decode_steps": True, "async_sched_mode": "async",
        # every logit: a request may ask for its prompt's logprobs
        "materialize_only_last_token_logits": False,
        # at temperature T the logprob is the tempered distribution's
        "logprobs_mode": "processed_logprobs",
        "sampling_backend": "torch",   # flashinfer refuses a request with a seed
        "num_speculative_tokens": 0, "refit_backend": None, "refit_execution_batch_bytes": None,
    }
    if num_experts:
        megatron["moe_router_dtype"] = "fp32"   # the inference kernels route in fp32
        generation["mcore_generation_config"].update(
            transformer_impl="inference_optimized", moe_router_dtype="fp32",
            inference_grouped_gemm_backend="torch", refit_backend="nccl")


def _serve_gated_delta_net(policy_config: Dict[str, Any], batch_invariant: bool) -> None:
    """The megatron sampler's settings for a model with Gated DeltaNet layers."""
    engine = policy_config["generation"]["mcore_generation_config"]
    # The engine holds each layer's recurrent state for every request slot and takes the slots' memory out of
    # buffer_size_gb, ahead of the KV cache (Megatron-LM dynamic_context.py). 256 is the count Qwen3.5-9B ran
    # with at 4 GiB a GPU, the largest model it ran on; what a slot holds in batch-invariant mode is not measured.
    engine["max_requests"] = 256
    megatron = policy_config["megatron_cfg"]
    if batch_invariant:
        # The layer's convolution and Triton kernels read these at import; NeMo RL names the first and the last
        # for a hybrid model in its own batch-invariant preset (zero_train_gen_mismatch.py).
        megatron["env_vars"] = {**megatron["env_vars"], "MAMBA_DETERMINISTIC": "1",
                                "CAUSAL_CONV1D_DETERMINISTIC": "1", "TRITON_CACHE_AUTOTUNING": "1"}
    else:
        # the layer takes a prompt in several steps in batch-invariant mode only: here a prompt has to fit one
        engine["enable_chunked_prefill"] = False


def _num_experts(raw_config: Dict[str, Any]) -> int:
    """Routed experts per MoE layer from config.json; 0 for a dense model (neither key)."""
    for key in ("num_local_experts", "num_experts"):  # gpt-oss/Mixtral, Qwen MoE
        if key in raw_config:
            return int(raw_config[key])
    return 0


def _declares_untied_unembedding(raw_config: Dict[str, Any]) -> bool:
    """Whether config.json says the output layer has a weight of its own. False for a config that omits the
    top-level key: its model class then decides (SmolLM3's ties), and this server does not load the class.
    Megatron-Bridge reads the key at the top level for some composite models and in text_config for others, so a
    tie at either level counts."""
    return raw_config.get("tie_word_embeddings") is False and not text_config(raw_config).get("tie_word_embeddings")


def _megatron_lora_targets(lora_config: Dict[str, Any], raw_config: Dict[str, Any]) -> list:
    """Megatron module names for the SDK's LoRA flags (train_attn, train_mlp, train_unembed). train_unembed is
    applied only to an output layer with its own weight: Megatron-Bridge merges an adapter into the weight it
    wraps, so on a tied one the trainer would use an adapter the engine never gets."""
    targets = []
    if lora_config["train_attn"]:
        targets += ["linear_qkv", "linear_proj"]
    if lora_config["train_mlp"]:
        targets += ["linear_fc1", "linear_fc2"]
    if lora_config["train_unembed"]:
        if _declares_untied_unembedding(raw_config):
            targets += ["output_layer"]
        elif not targets:
            raise ValueError("lora_config trains only the unembedding, and a LoRA on an output layer tied to the "
                             "embedding does not reach the engine: this needs a model whose config.json sets "
                             "tie_word_embeddings to false")
        else:
            logger.warning("train_unembed is not applied: config.json does not set tie_word_embeddings to false, "
                           "and a LoRA on a tied output layer does not reach the engine")
    if not targets:
        raise ValueError("LoRA rank > 0 with train_attn, train_mlp and train_unembed all false")
    return targets


def _deep_merge(base: dict, overrides: dict) -> None:
    """Recursively merge overrides into base dict."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
