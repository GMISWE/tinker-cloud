"""NeMo RL backend knobs: every NEMORL_* / NRL_* variable the backend reads.

`backend_overrides` keys that are not fields here are deep-merged into the
NeMo RL MasterConfig dict by the argument builder (raw config overrides).
"""
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import Field, model_validator

from ...env_config import EnvConfig


class NemoRLConfig(EnvConfig):
    max_seq_len_cap: int = Field(32768, description="Ceiling when sizing max_seq_len up to the model's context")
    max_seq_len: Optional[int] = Field(None, description="Sequence length to size for; None = the model's context, capped by max_seq_len_cap")
    debug_train_only: bool = Field(False, description="No inference engine and no reference model; steps never refit")
    staleness_k: int = Field(0, ge=0, description="Refit-elision bound: defer the engine refit while latest - synced <= k; 0 = refit every step")
    default_tp: Optional[int] = Field(None, description="Force tensor parallel size")
    train_mbs: int = Field(1, description="Static micro-batch size when dynamic batching is off")
    train_mb_tokens: Optional[int] = Field(None, description="Dynamic-batch token budget; 0 disables; None = min(max_seq_len, 8192)")
    megatron: bool = Field(False, description="Use the Megatron worker instead of DTensor")
    megatron_a_init: str = Field("xavier", description="Megatron LoRA A init method")
    megatron_precision_aware: bool = Field(True, description="use_precision_aware_optimizer")
    megatron_ep: int = Field(1, ge=1, description="Megatron expert_model_parallel_size; > 1 needs a model with experts")
    megatron_recompute: bool = Field(False, description="Megatron full activation recompute, one layer at a time (NeMo RL's uniform method)")
    megatron_alloc_conf: Optional[str] = Field(None, description="PYTORCH_CUDA_ALLOC_CONF for the Megatron workers (e.g. expandable_segments:True); None = the server's environment, else the raylet's; sampler=megatron refuses expandable_segments:True")
    megatron_logprob_chunk_size: Optional[int] = Field(None, ge=1, description="Megatron logprobs over sequence chunks of this many tokens, fp32 per chunk; None = the whole sequence at once")
    step_row_cap: int = Field(2 ** 20, ge=1, description="Most rows one optimizer step trains (the split train API's gbs), rounded down to DP x MBS; a forward_backward past it is refused")
    refit_buffer_memory_ratio: float = Field(0.3, description="Share of free GPU memory for the IPC refit buffer")
    vllm_max_connections: Optional[int] = Field(None, description="Concurrent connections per vLLM worker server; None = unbounded (engine queue)")
    vllm_max_logprobs: int = Field(20, ge=1, description="vLLM max_logprobs: cap on topk_sample_logprobs / topk_prompt_logprobs per request")
    vllm_gpu_memory_utilization: float = Field(0.6, gt=0, le=1, description="Share of each GPU's memory vLLM takes for weights and KV cache; colocated, the Megatron worker's frozen weights stay on the GPU beside it")
    sampler: Literal["vllm", "megatron"] = Field("vllm", description="Engine that samples. megatron: Megatron's own, on the trainer's GPUs; with megatron_batch_invariant, at temperature 1 without top-p or top-k a sampled logprob has the trainer's bits; serves text requests only (of a vision-language checkpoint, the language model alone), no stop strings and no top-k logprobs; needs megatron=True")
    megatron_batch_invariant: bool = Field(True, description="sampler=megatron: training and sampling run the batch-invariant kernels, which give a sampled logprob the trainer's bits. An operator turns it off to measure what those kernels cost on a new model: the sampler's other settings (FlashAttention 4, lengths in multiples of 64) stay; the bits may then differ, and a model with Gated DeltaNet layers takes no prompt longer than one engine step. Such a model gets 256 request slots, sized on Qwen3.5-9B, the largest model it ran on; their memory comes out of megatron_kv_cache_gb")
    megatron_kv_cache_gb: int = Field(10, ge=1, description="KV cache of the megatron sampler on each GPU, in GiB; a large model needs less: Qwen3-30B-A3B on four 80 GB GPUs ran out of memory at 10, and in one of three long runs at 6")
    # specs/021: vLLM either shares the training GPUs (sleeps during training,
    # IPC refit) or owns `inference_gpus` of create_model's num_gpus (NCCL refit).
    colocated: bool = Field(True, description="vLLM shares the training GPUs; False = separate inference GPUs")
    inference_gpus: Optional[int] = Field(None, description="GPUs vLLM owns when colocated=False, taken from num_gpus")
    inference_tp: Optional[int] = Field(None, ge=1, description="vLLM tensor parallel size (pipeline 1); None = the trainer's TP and PP when colocated, 1 when colocated=False; split leaders = inference_gpus / TP")

    ENV = {
        "max_seq_len_cap": "TINKERCLOUD_MAX_SEQ_LEN_CAP",
        "max_seq_len": "NEMORL_MAX_SEQ_LEN",
        "debug_train_only": "NEMORL_DEBUG_TRAIN_ONLY",
        "staleness_k": "NEMORL_STALENESS_K",
        "default_tp": "NEMORL_DEFAULT_TP",
        "train_mbs": "NEMORL_TRAIN_MBS",
        "train_mb_tokens": "NEMORL_TRAIN_MB_TOKENS",
        "megatron": "NEMORL_MEGATRON",
        "megatron_a_init": "NEMORL_MEGATRON_A_INIT",
        "megatron_precision_aware": "NEMORL_MEGATRON_PRECISION_AWARE",
        "megatron_ep": "NEMORL_MEGATRON_EP",
        "megatron_recompute": "NEMORL_MEGATRON_RECOMPUTE",
        "megatron_logprob_chunk_size": "NEMORL_MEGATRON_LOGPROB_CHUNK_SIZE",
        "megatron_alloc_conf": "NEMORL_MEGATRON_ALLOC_CONF",
        "step_row_cap": "NEMORL_STEP_ROW_CAP",
        "refit_buffer_memory_ratio": "NRL_REFIT_BUFFER_MEMORY_RATIO",
        "vllm_max_connections": "TINKERCLOUD_VLLM_MAX_CONNECTIONS",
        "vllm_max_logprobs": "NEMORL_VLLM_MAX_LOGPROBS",
        "vllm_gpu_memory_utilization": "NEMORL_VLLM_GPU_MEMORY_UTILIZATION",
        "sampler": "NEMORL_SAMPLER",
        "megatron_kv_cache_gb": "NEMORL_MEGATRON_KV_CACHE_GB",
        "megatron_batch_invariant": "NEMORL_MEGATRON_BATCH_INVARIANT",
        "colocated": "NEMORL_COLOCATED",
        "inference_gpus": "NEMORL_INFERENCE_GPUS",
        "inference_tp": "NEMORL_INFERENCE_TP",
    }

    @property
    def inference_gpu_count(self) -> int:
        """0 while colocated; the validated count otherwise."""
        if self.colocated:
            return 0
        assert self.inference_gpus is not None  # _check_inference_split
        return self.inference_gpus

    @property
    def split_inference_tp(self) -> int:
        """vLLM TP on its own GPUs (colocated=False): inference_tp, 1 when unset."""
        assert not self.colocated
        return 1 if self.inference_tp is None else self.inference_tp

    def vllm_layout(self, train_tp: int, train_pp: int) -> Tuple[int, int]:
        """(tensor, pipeline) parallel sizes of each vLLM engine."""
        if not self.colocated:
            return self.split_inference_tp, 1
        if self.inference_tp is None:
            return train_tp, train_pp  # one engine per training model-parallel group
        return self.inference_tp, 1

    @model_validator(mode="after")
    def _check_inference_split(self) -> "NemoRLConfig":
        if self.colocated:
            if self.inference_gpus is not None:
                raise ValueError("inference_gpus has no meaning while colocated=True")
            return self
        if self.inference_gpus is None or self.inference_gpus < 1:
            raise ValueError("colocated=False needs inference_gpus >= 1")
        if self.inference_gpus % self.split_inference_tp != 0:
            raise ValueError(
                f"inference_gpus={self.inference_gpus} is not a multiple of inference_tp={self.split_inference_tp}"
            )
        return self

    @model_validator(mode="after")
    def _check_sampler(self) -> "NemoRLConfig":
        if self.sampler == "megatron":
            wrong = [text for bad, text in (
                (not self.megatron, "megatron=True"),
                (not self.colocated, "colocated=True"),
                (self.staleness_k > 0, "staleness_k=0 (it samples the trainer's own weights)"),
                (self.inference_tp is not None, "inference_tp unset (it has the trainer's layout)"),
            ) if bad]
            if wrong:
                raise ValueError(f"sampler=megatron needs {', '.join(wrong)}")
        return self

    @classmethod
    def split_overrides(cls, overrides: Optional[Dict[str, Any]]) -> Tuple["NemoRLConfig", Dict[str, Any]]:
        """(config from env + known override keys, remaining raw NeMo RL config overrides)."""
        known = {k: v for k, v in (overrides or {}).items() if k in cls.model_fields}
        raw = {k: v for k, v in (overrides or {}).items() if k not in cls.model_fields}
        return cls.from_env(known), raw
