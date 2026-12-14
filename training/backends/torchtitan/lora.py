import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from ..common.lora import flag_modules
from ...checkpoints.interchange import ADAPTER_CONFIG_FILE, hf_adapter_dir
from ...models.requests import LoraConfig


@dataclass(frozen=True)
class LoraSpec:
    rank: int
    alpha: int
    dropout: float
    train_attn: bool
    train_mlp: bool
    train_unembed: bool
    target_modules: Tuple[str, ...]

    @property
    def scale(self) -> float:
        if self.rank == 0:
            raise ValueError("full fine-tuning has no LoRA scale")
        return self.alpha / self.rank


def lora_spec(raw: Optional[Mapping[str, Any]] = None) -> LoraSpec:
    """Defaults match the wire. A dropout outside [0, 1] or a negative rank is rejected, and so is a LoRA that
    trains neither attention nor MLP. Full fine-tuning (rank 0) has no target modules."""
    cfg = LoraConfig.model_validate(dict(raw or {}))
    alpha = cfg.rank if cfg.alpha is None else cfg.alpha
    targets = flag_modules(cfg.train_attn, cfg.train_mlp) if cfg.rank > 0 else ()
    return LoraSpec(
        rank=cfg.rank, alpha=alpha, dropout=cfg.dropout,
        train_attn=cfg.train_attn, train_mlp=cfg.train_mlp, train_unembed=cfg.train_unembed,
        target_modules=targets,
    )


def write_adapter_config(root: Path, spec: LoraSpec, base_model: str) -> None:
    if spec.rank == 0:
        raise ValueError("full fine-tuning has no adapter config")
    dest = Path(hf_adapter_dir(str(root)))
    dest.mkdir(parents=True, exist_ok=True)
    config = {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "lora_alpha": spec.alpha,
        "peft_type": "LORA",
        "r": spec.rank,
        "target_modules": list(spec.target_modules),
        "task_type": "CAUSAL_LM",
    }
    (dest / ADAPTER_CONFIG_FILE).write_text(json.dumps(config, indent=2, sort_keys=True))
