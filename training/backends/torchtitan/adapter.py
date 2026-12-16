"""LoRA parameter names of TorchTitan's Qwen3 model <-> the keys of a Hugging Face PEFT adapter.

TorchTitan puts a LoRA pair under each adapted linear as `<linear>.lora_a.weight` and `<linear>.lora_b.weight`,
and names the linears for its own model (`layers.0.attention.qkv_linear.wq`, `layers.0.feed_forward.w1`).
PEFT, and vLLM through it, read `base_model.model.<hf module>.lora_A.weight` and `.lora_B.weight`. The factors
have the same shapes in both: A is [rank, in features] and B is [out features, rank]. So the mapping renames
and moves nothing else, and a round trip returns every tensor unchanged.

The module names are those of torchtitan.models.qwen3.state_dict_adapter.Qwen3StateDictAdapter.from_hf_map,
which tests/unit/backends/torchtitan/test_adapter.py compares with when TorchTitan is importable.
"""
import re
from typing import Dict, List, Mapping, NoReturn, Set

import torch

from ..automodel.adapter import peft_key, strip_wrappers

# TorchTitan linear -> Hugging Face module, for the dense Qwen3 layer
ATTENTION = {"qkv_linear.wq": "q_proj", "qkv_linear.wk": "k_proj", "qkv_linear.wv": "v_proj", "wo": "o_proj"}
FEED_FORWARD = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}

_NATIVE = re.compile(
    r"^layers\.(?P<layer>\d+)\.(?:attention\.(?P<attn>qkv_linear\.w[qkv]|wo)|feed_forward\.(?P<ffn>w[123]))"
    r"\.lora_(?P<factor>[ab])\.weight$")


def hf_name(native: str) -> str:
    """`layers.0.attention.qkv_linear.wq.lora_a.weight` -> `model.layers.0.self_attn.q_proj.lora_A.weight`.
    Raises ValueError for a name that is not a LoRA factor of an attention or feed-forward linear."""
    m = _NATIVE.match(strip_wrappers(native))
    if m is None:
        raise ValueError(f"{native!r} is not the LoRA factor of an attention or feed-forward linear "
                         "of TorchTitan's Qwen3 model")
    module = f"self_attn.{ATTENTION[m['attn']]}" if m["attn"] else f"mlp.{FEED_FORWARD[m['ffn']]}"
    return f"model.layers.{m['layer']}.{module}.lora_{m['factor'].upper()}.weight"


def to_peft(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """{TorchTitan LoRA parameter name: tensor} -> {PEFT key: tensor}."""
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        key = peft_key(hf_name(name))
        if key in out:
            raise ValueError(f"{name!r} and another parameter both map to {key!r}")
        out[key] = tensor.contiguous()
    return out


def from_peft(weights: Mapping[str, torch.Tensor], like: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The inverse of to_peft for the model whose LoRA parameters are `like`: {TorchTitan name: tensor}.
    Raises ValueError when the keys are not exactly this model's, or a tensor has another shape than the
    parameter it fills (an adapter of another rank)."""
    wanted = {name: peft_key(hf_name(name)) for name in like}
    if set(wanted.values()) != set(weights):
        _key_error(set(weights), set(wanted.values()))
    out: Dict[str, torch.Tensor] = {}
    for name, key in wanted.items():
        if tuple(weights[key].shape) != tuple(like[name].shape):
            raise ValueError(f"{key}: shape {tuple(weights[key].shape)}, but {name} is {tuple(like[name].shape)}")
        out[name] = weights[key]
    return out


def _key_error(got: Set[str], wanted: Set[str]) -> NoReturn:
    missing: List[str] = sorted(wanted - got)
    unknown: List[str] = sorted(got - wanted)
    raise ValueError(f"adapter keys are not this model's LoRA: {len(missing)} missing (first: {missing[:1]}), "
                     f"{len(unknown)} unknown (first: {unknown[:1]})")
