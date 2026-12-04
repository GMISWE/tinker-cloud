"""Automodel backend knobs: every AUTOMODEL_* variable the backend reads.

A training group is shared by every LoRA tenant with the same base model and
LoRA signature, and one vLLM serves every tenant of a base model, so their
sizes are server configuration: no request may set them. Fields without a
default are required; a server started without them fails at startup.
"""
from pydantic import Field, model_validator

from ...env_config import EnvConfig

# The ranks vLLM 0.29 accepts for --max-lora-rank (vllm/config/lora.py). An
# int field checked against this set, not a Literal: env values arrive as
# strings and pydantic does not coerce a string into an int Literal.
VLLM_MAX_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def vllm_lora_rank(rank: int) -> int:
    """The smallest --max-lora-rank vLLM accepts that holds an adapter of `rank`.
    Raises ValueError above the largest."""
    for accepted in VLLM_MAX_LORA_RANKS:
        if accepted >= rank:
            return accepted
    raise ValueError(f"vLLM serves LoRA ranks up to {VLLM_MAX_LORA_RANKS[-1]}, not {rank}")


class AutomodelConfig(EnvConfig):
    train_gpus: int = Field(ge=1, description="FSDP2 ranks (one GPU each) per training group")
    max_loras: int = Field(ge=1, description="vLLM --max-loras: adapters resident on the GPU at once")
    max_lora_rank: int = Field(description="vLLM --max-lora-rank; create_model refuses a larger LoRA rank")
    max_cpu_loras: int = Field(ge=1, description="vLLM --max-cpu-loras: adapters cached in host memory")
    micro_batch_rows: int = Field(ge=1, description="rows per forward/backward on a rank; a row count, not a "
                                                    "token budget, so every rank runs the same number of steps")
    activation_checkpointing: bool = Field(description="recompute each decoder layer's activations in backward "
                                                       "(Automodel's full activation checkpointing) instead of "
                                                       "holding them: a long row's activations fill a rank's GPU; "
                                                       "the cost is one extra forward pass per step")

    ENV = {
        "train_gpus": "AUTOMODEL_TRAIN_GPUS",
        "max_loras": "AUTOMODEL_MAX_LORAS",
        "max_lora_rank": "AUTOMODEL_MAX_LORA_RANK",
        "max_cpu_loras": "AUTOMODEL_MAX_CPU_LORAS",
        "micro_batch_rows": "AUTOMODEL_MICRO_BATCH_ROWS",
        "activation_checkpointing": "AUTOMODEL_ACTIVATION_CHECKPOINTING",
    }

    @model_validator(mode="after")
    def _check_lora_limits(self) -> "AutomodelConfig":
        # dion's Muon, primed at every group's setup, all-to-alls each sharded LoRA factor and
        # asserts its sharded dimension (the rank of A) divides by the rank count: a power of two
        # divides every power-of-two rank from train_gpus up; create_model refuses the smaller ones
        if self.train_gpus & (self.train_gpus - 1):
            raise ValueError(f"train_gpus={self.train_gpus} must be a power of two: each LoRA factor is "
                             "sharded over the training ranks and its rank must divide by their count")
        if self.max_lora_rank not in VLLM_MAX_LORA_RANKS:
            raise ValueError(f"max_lora_rank={self.max_lora_rank} is not one vLLM accepts: {VLLM_MAX_LORA_RANKS}")
        # vLLM refuses this at boot; failing here names the variable instead
        if self.max_cpu_loras < self.max_loras:
            raise ValueError(f"max_cpu_loras={self.max_cpu_loras} must be >= max_loras={self.max_loras}")
        return self
