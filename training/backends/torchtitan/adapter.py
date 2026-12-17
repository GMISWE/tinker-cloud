"""LoRA parameters of TorchTitan's dense Qwen3 model <-> the keys of a Hugging Face PEFT adapter.

TorchTitan fuses projections. Attention has one `qkv_linear.wqkv` and the feed-forward has one `w13`, and the LoRA
transform wraps each fused linear as one module: `<linear>.lora_a.weight` and `<linear>.lora_b.weight`
(torchtitan/models/common/lora.py). PEFT, and vLLM through it, read one pair per logical projection:
`base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight` and so on. So the export splits a fused pair and
the import merges the logical pairs back:

  wqkv   A [rank, in]            -> the same A for q_proj, k_proj and v_proj
         B [n_kv * (h + 2) * d, rank]   -> q_proj B, k_proj B, v_proj B (h = heads per KV head, d = head dim)
         The rows of B are grouped by KV head, as the rows of the base weight are: [n_kv, h + 2, d], with the h
         query heads first, then the key, then the value. They are not three contiguous blocks. The split is
         Qwen3 StateDictAdapter's `_split_qkv_linear`, applied to B.
  w13    A [rank, in]            -> the same A for gate_proj and up_proj
         B [2, F, rank]          -> gate_proj B (index 0) and up_proj B (index 1), the order `_split_stacked_linear`
                                    unbinds w13 in
  wo, w2 one pair each           -> o_proj, down_proj, renamed only

A fused pair shares one A, so the sum of the logical deltas equals the fused delta exactly. The import refuses an
adapter whose q, k and v (or gate and up) A factors differ: one shared A cannot hold them.

tests/unit/backends/torchtitan/test_adapter.py checks the fused names, the stack order and the split against
TorchTitan's source when it is installed.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, NoReturn, Set, Tuple

import torch

from ..automodel.adapter import peft_key, strip_wrappers

WQKV, WO, W13, W2 = "attention.qkv_linear.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2"

# fused TorchTitan linear -> the Hugging Face modules it holds, in the order its factors are split
LOGICAL = {
    WQKV: ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    WO: ("self_attn.o_proj",),
    W13: ("mlp.gate_proj", "mlp.up_proj"),
    W2: ("mlp.down_proj",),
}

_NATIVE = re.compile(
    r"^layers\.(?P<layer>\d+)\.(?P<linear>attention\.qkv_linear\.wqkv|attention\.wo|feed_forward\.w13|feed_forward\.w2)"
    r"\.lora_(?P<factor>[ab])\.weight$")


@dataclass(frozen=True)
class QkvLayout:
    """The shape of the fused QKV projection: `heads_per_kv` query heads share each key and value head."""
    heads_per_kv: int
    head_dim: int

    @property
    def group(self) -> int:
        return self.heads_per_kv + 2


def _parse(native: str) -> Tuple[str, str, str]:
    m = _NATIVE.match(strip_wrappers(native))
    if m is None:
        raise ValueError(f"{native!r} is not the LoRA factor of a fused attention or feed-forward linear "
                         "of TorchTitan's Qwen3 model")
    return m["layer"], m["linear"], m["factor"]


def hf_names(native: str) -> Tuple[str, ...]:
    """The Hugging Face names a native LoRA factor splits into:
    `layers.0.attention.qkv_linear.wqkv.lora_a.weight` -> the lora_A of q_proj, k_proj and v_proj.
    Raises ValueError for a name that is not a LoRA factor of a fused attention or feed-forward linear."""
    layer, linear, factor = _parse(native)
    return tuple(f"model.layers.{layer}.{module}.lora_{factor.upper()}.weight" for module in LOGICAL[linear])


def _split(linear: str, factor: str, tensor: torch.Tensor, layout: QkvLayout) -> Tuple[torch.Tensor, ...]:
    if factor == "a":
        if tensor.dim() != 2:
            raise ValueError(f"a LoRA A factor is [rank, in], not {tuple(tensor.shape)}")
        return (tensor,) * len(LOGICAL[linear])      # one shared A, copied to every logical projection
    if linear == W13:
        if tensor.dim() != 3 or tensor.shape[0] != 2:
            raise ValueError(f"the B factor of w13 is [2, F, rank], not {tuple(tensor.shape)}")
        return (tensor[0], tensor[1])
    if tensor.dim() != 2:
        raise ValueError(f"a LoRA B factor is [out, rank], not {tuple(tensor.shape)}")
    if linear != WQKV:
        return (tensor,)
    rows, rank = tensor.shape
    if rows % (layout.group * layout.head_dim):
        raise ValueError(f"the B factor of wqkv has {rows} rows, not a multiple of ({layout.heads_per_kv} + 2) "
                         f"* {layout.head_dim}")
    packed = tensor.reshape(rows // (layout.group * layout.head_dim), layout.group, layout.head_dim, rank)
    h = layout.heads_per_kv
    return tuple(part.reshape(-1, rank) for part in (packed[:, :h], packed[:, h], packed[:, h + 1]))


def _merge(name: str, linear: str, factor: str, parts: List[torch.Tensor], layout: QkvLayout) -> torch.Tensor:
    if factor == "a":
        if any(not torch.equal(parts[0], other) for other in parts[1:]):
            projections = "/".join(m.rsplit(".", 1)[-1] for m in LOGICAL[linear])
            raise ValueError(f"{name}: the A factors of {projections} differ, but one fused projection holds one A")
        return parts[0].clone()
    if linear == W13:
        if parts[0].shape != parts[1].shape:
            raise ValueError(f"{name}: the B factors of gate_proj and up_proj have shapes {tuple(parts[0].shape)} "
                             f"and {tuple(parts[1].shape)}")
        return torch.stack(parts, dim=0)
    if linear != WQKV:
        return parts[0].clone()
    q, k, v = parts
    rank, d, h = q.shape[1], layout.head_dim, layout.heads_per_kv
    if k.shape != v.shape or k.shape[1] != rank or k.shape[0] % d or q.shape[0] != (k.shape[0] // d) * h * d:
        raise ValueError(f"{name}: the B factors of q_proj, k_proj and v_proj have shapes {tuple(q.shape)}, "
                         f"{tuple(k.shape)} and {tuple(v.shape)}, which no group of {h} query heads per key and "
                         f"value head of size {d} makes")
    n_kv = k.shape[0] // d
    packed = torch.cat([q.reshape(n_kv, h, d, rank), k.reshape(n_kv, 1, d, rank), v.reshape(n_kv, 1, d, rank)], dim=1)
    return packed.reshape(-1, rank)


def to_peft(state: Mapping[str, torch.Tensor], layout: QkvLayout) -> Dict[str, torch.Tensor]:
    """{TorchTitan LoRA parameter name: tensor} -> {PEFT key: tensor}."""
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        _, linear, factor = _parse(name)
        for hf, part in zip(hf_names(name), _split(linear, factor, tensor, layout)):
            key = peft_key(hf)
            if key in out:
                raise ValueError(f"{name!r} and another parameter both map to {key!r}")
            out[key] = part.clone(memory_format=torch.contiguous_format)
    return out


def from_peft(weights: Mapping[str, torch.Tensor], like: Mapping[str, torch.Tensor], layout: QkvLayout) -> Dict[str, torch.Tensor]:
    """The inverse of to_peft for the model whose LoRA parameters are `like`: {TorchTitan name: tensor}.
    Raises ValueError when two parameters map to one key, when the keys are not exactly this model's, when the
    A factors of a fused projection differ, or when a merged tensor has another shape than the parameter it
    fills (an adapter of another rank)."""
    plan = {name: tuple(peft_key(hf) for hf in hf_names(name)) for name in like}
    owner: Dict[str, str] = {}
    for name, keys in plan.items():
        for key in keys:
            if key in owner:
                raise ValueError(f"{name!r} and {owner[key]!r} both map to {key!r}")
            owner[key] = name
    if set(owner) != set(weights):
        _key_error(set(weights), set(owner))
    out: Dict[str, torch.Tensor] = {}
    for name, keys in plan.items():
        _, linear, factor = _parse(name)
        merged = _merge(name, linear, factor, [weights[k] for k in keys], layout)
        if tuple(merged.shape) != tuple(like[name].shape):
            raise ValueError(f"{name}: the adapter's {', '.join(keys)} make shape {tuple(merged.shape)}, "
                             f"but the model's parameter is {tuple(like[name].shape)}")
        out[name] = merged
    return out


def _key_error(got: Set[str], wanted: Set[str]) -> NoReturn:
    missing: List[str] = sorted(wanted - got)
    unknown: List[str] = sorted(got - wanted)
    raise ValueError(f"adapter keys are not this model's LoRA: {len(missing)} missing (first: {missing[:1]}), "
                     f"{len(unknown)} unknown (first: {unknown[:1]})")
