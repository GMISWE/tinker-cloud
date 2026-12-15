"""LoRA on an MLX model, in the shape the wire asks for.

mlx-lm converts only the last blocks and reads a scale, not PEFT's alpha.
This module converts every block and sets scale to alpha / rank.
"""
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Set

from ..automodel.lora import factor_seed
from ..base import BackendError


@dataclass(frozen=True)
class LoraSpec:
    """A LoRA the backend can train. Full fine-tuning is not a value of this.
    train_unembed adapts lm_head, or the tied embed_tokens when the model has no lm_head."""

    rank: int
    alpha: float
    scale: float
    dropout: float
    train_attn: bool
    train_mlp: bool
    train_unembed: bool
    seed: Optional[int]   # the request's; None derives one from the model id (automodel's tenant_seed)


def lora_spec(lora_config: Optional[Dict[str, Any]]) -> LoraSpec:
    """The wire's LoRA object, or BackendError when this backend cannot train it."""
    cfg = dict(lora_config or {})
    rank = int(cfg.get("rank", 0))
    if rank <= 0:
        raise BackendError(
            "mlx trains LoRA only; rank 0 is full fine-tuning",
            backend="mlx", operation="create_model",
        )
    # The wire's LoraConfig leaves alpha null, and its description says that means rank.
    raw_alpha = cfg.get("alpha")
    alpha = float(rank if raw_alpha is None else raw_alpha)
    return LoraSpec(
        rank=rank,
        alpha=alpha,
        scale=alpha / rank,
        dropout=float(cfg.get("dropout", 0.0)),
        train_attn=bool(cfg.get("train_attn", True)),
        train_mlp=bool(cfg.get("train_mlp", True)),
        train_unembed=bool(cfg.get("train_unembed", True)),
        seed=None if cfg.get("seed") is None else int(cfg["seed"]),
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


def tied_embedding_owner(model):
    """The module whose `embed_tokens` is also the unembedding, or None for a model with an `lm_head`."""
    inner = getattr(model, "model", model)
    if getattr(model, "lm_head", None) is None and hasattr(inner, "embed_tokens"):
        return inner
    return None


def adapt(model, spec: LoraSpec) -> None:
    """Replace every selected linear in every block, and the unembedding when asked, with a LoRA layer.
    Freeze the base weights."""
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, QuantizedSwitchLinear, SwitchLinear
    from mlx_lm.tuner.utils import linear_to_lora_layers

    body = transformer_body(model)
    keys: Set[str] = set()
    experts: Set[str] = set()

    def collect(path, module):
        if isinstance(module, (nn.Linear, nn.QuantizedLinear, nn.Embedding)):
            keys.add(path)
        elif isinstance(module, (SwitchLinear, QuantizedSwitchLinear)):
            experts.add(path)

    for layer in body.layers:
        layer.apply_to_modules(collect)
    chosen = {key for key in keys if _keep(key, spec)}
    skipped = sorted(key for key in experts if _keep(key, spec))
    if skipped:
        # a mixture-of-experts layer holds one weight per expert; the adapter file has no form for it yet
        raise BackendError(
            f"mlx does not adapt mixture-of-experts layers ({len(skipped)} selected, the first is {skipped[0]})",
            backend="mlx", operation="create_model",
        )
    head = getattr(model, "lm_head", None)
    inner = tied_embedding_owner(model)
    tied = inner is not None
    if spec.train_unembed and not (tied or isinstance(head, (nn.Linear, nn.QuantizedLinear))):
        raise BackendError(
            f"mlx found no unembedding to adapt on {type(model).__name__}; train_unembed=True",
            backend="mlx", operation="create_model",
        )
    if not chosen and not spec.train_unembed:
        raise BackendError(
            "mlx LoRA selected no layers (train_attn and train_mlp select none in the blocks, and train_unembed is false)",
            backend="mlx", operation="create_model",
        )
    model.freeze()
    linear_to_lora_layers(
        body,
        len(body.layers),
        {"rank": spec.rank, "scale": spec.scale, "dropout": spec.dropout, "keys": chosen},
    )
    if spec.train_unembed:
        lora = {"r": spec.rank, "scale": spec.scale, "dropout": spec.dropout}
        if tied:
            inner.embed_tokens = LoRAEmbedding.from_base(inner.embed_tokens, **lora)
        else:
            model.lm_head = LoRALinear.from_base(head, **lora)

    def thaw(_path, module):
        if isinstance(module, (LoRALinear, LoRAEmbedding)):
            module.freeze()
            module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    model.apply_to_modules(thaw)


def seed_factors(model, seed: int, name_of: Callable[[str, Any], str]) -> None:
    """Draw every LoRA layer's A factor again from `seed`, uniform in +-1/sqrt(its rows) as mlx-lm draws it: a
    linear's input width, an embedding's vocabulary. B stays 0. Each factor's key is automodel's factor_seed of
    the seed and the factor's name (`name_of(path, module)`, its PEFT key), so a factor does not depend on which
    other layers are adapted. The keys are explicit because mlx-lm's draw reads MLX's global generator, and
    mx.random.state has no setter (item assignment raises TypeError, and rebinding the attribute does not
    reach the generator), so that generator cannot be seeded and restored; this draw does not read it."""
    import mlx.core as mx
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

    for path, module in model.named_modules():
        if isinstance(module, (LoRALinear, LoRAEmbedding)):
            bound = 1 / math.sqrt(module.lora_a.shape[0])
            key = mx.random.key(factor_seed(seed, name_of(path, module)))
            module.lora_a = mx.random.uniform(low=-bound, high=bound, shape=module.lora_a.shape, key=key)
