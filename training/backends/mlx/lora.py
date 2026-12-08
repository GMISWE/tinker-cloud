"""LoRA on an MLX model, in the shape the wire asks for.

mlx-lm converts only the last blocks and reads a scale, not PEFT's alpha.
This module converts every block and sets scale to alpha / rank.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Set

from ..base import BackendError


@dataclass(frozen=True)
class LoraSpec:
    """A LoRA the backend can train. Full fine-tuning and the unembedding are not values of this."""

    rank: int
    alpha: float
    scale: float
    dropout: float
    train_attn: bool
    train_mlp: bool


def lora_spec(lora_config: Optional[Dict[str, Any]]) -> LoraSpec:
    """The wire's LoRA object, or BackendError when this backend cannot train it."""
    cfg = dict(lora_config or {})
    rank = int(cfg.get("rank", 0))
    if rank <= 0:
        raise BackendError(
            "mlx trains LoRA only; rank 0 is full fine-tuning",
            backend="mlx", operation="create_model",
        )
    if bool(cfg.get("train_unembed", True)):
        raise BackendError(
            "mlx does not train the unembedding; train_unembed=True",
            backend="mlx", operation="create_model",
        )
    alpha = float(cfg.get("alpha", 0))
    return LoraSpec(
        rank=rank,
        alpha=alpha,
        scale=alpha / rank,
        dropout=float(cfg.get("dropout", 0.0)),
        train_attn=bool(cfg.get("train_attn", True)),
        train_mlp=bool(cfg.get("train_mlp", True)),
    )


def transformer_body(model):
    """The module whose `.layers` mlx-lm's converter walks. Some models are that module.
    mlx-lm's Llama wrapper keeps the blocks on `.model`."""
    if hasattr(model, "layers"):
        return model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    raise BackendError(
        f"{type(model).__name__} has no transformer blocks to adapt",
        backend="mlx", operation="create_model",
    )


def _keep(key: str, spec: LoraSpec) -> bool:
    attn = "attn" in key or "attention" in key
    mlp = "mlp" in key or "feed_forward" in key or "ffn" in key
    if attn:
        return spec.train_attn
    if mlp:
        return spec.train_mlp
    return spec.train_attn and spec.train_mlp


def adapt(model, spec: LoraSpec) -> None:
    """Replace every selected linear in every block with a LoRA linear, and freeze the base weight."""
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
    from mlx_lm.tuner.utils import linear_to_lora_layers

    body = transformer_body(model)
    keys: Set[str] = set()

    def collect(path, module):
        if isinstance(module, (nn.Linear, nn.QuantizedLinear, nn.Embedding)):
            keys.add(path)

    for layer in body.layers:
        layer.apply_to_modules(collect)
    chosen = {key for key in keys if _keep(key, spec)}
    if not chosen:
        raise BackendError(
            "mlx LoRA selected no layers (train_attn and train_mlp are both false, or the block has none)",
            backend="mlx", operation="create_model",
        )
    model.freeze()
    linear_to_lora_layers(
        body,
        len(body.layers),
        {"rank": spec.rank, "scale": spec.scale, "dropout": spec.dropout, "keys": chosen},
    )

    def thaw(_path, module):
        if isinstance(module, (LoRALinear, LoRAEmbedding, LoRASwitchLinear)):
            module.freeze()
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    model.apply_to_modules(thaw)
