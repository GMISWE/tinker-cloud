"""
The modules a request's LoRA flags adapt, by their HF names (as PEFT and vLLM read them).

train_attn -> q/k/v/o_proj, train_mlp -> gate/up/down_proj, the module names of the
Llama/Qwen family. A model with Gated DeltaNet layers (config `layer_types`
"linear_attention", Qwen3.5) adds `in_proj_qkv`, `in_proj_z` and `out_proj` to
train_attn. train_unembed is not applied here: the backends that read these names
train no LoRA on the unembedding.
"""
from typing import Any, Dict, Optional, Tuple

ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
# Gated DeltaNet's projections that train_attn adapts; in_proj_b/in_proj_a are not
DELTANET_MODULES = ("in_proj_qkv", "in_proj_z", "out_proj")
# layer types whose attention is q/k/v/o_proj: a sliding layer changes the mask, not the modules
# (nemo_automodel's GptOssAttention is one class for both, sliding_window set per layer type)
_SOFTMAX_LAYER_TYPES = ("full_attention", "sliding_attention")
# dense families whose config.json declares no layer_types: every layer is q/k/v/o_proj attention
# (Llama 3.1, Qwen2.5, Qwen3 and Qwen3-VL's text tower declare none). A hybrid family declares its
# layer kinds under keys of its own, so a model outside this list without layer_types is refused.
# Qwen3-VL's vision tower names its linears qkv, proj, linear_fc1 and linear_fc2, so these names
# match its text tower only.
_DENSE_MODEL_TYPES = ("llama", "qwen2", "qwen3", "qwen3_vl_text")


def text_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The language model's part of a raw config.json (text_config for a composite model)."""
    return raw["text_config"] if "text_config" in raw else raw


def lora_alpha(lora_config: Optional[Dict[str, Any]], rank: int) -> int:
    """The create's alpha. Absent or null means `rank`, as LoraConfig documents; 0 is kept."""
    if not lora_config:
        return rank
    alpha = lora_config.get("alpha")
    return rank if alpha is None else int(alpha)


def flag_modules(train_attn: bool, train_mlp: bool) -> Tuple[str, ...]:
    """Raises ValueError when neither is trained: the adapter would have no parameters."""
    targets = (ATTN_MODULES if train_attn else ()) + (MLP_MODULES if train_mlp else ())
    if not targets:
        raise ValueError("lora_config trains neither attention nor MLP: the adapter would have no parameters")
    return targets


def model_modules(targets: Tuple[str, ...], raw: Dict[str, Any]) -> Tuple[str, ...]:
    """`targets` (flag_modules) as this model names them, from its raw config.json. Raises ValueError for a
    layer type whose modules are not known here."""
    text = text_config(raw)
    if "layer_types" in text:
        types = set(text["layer_types"])
    else:
        model_type = text.get("model_type")   # a config may omit model_type: None is not a dense family
        if model_type not in _DENSE_MODEL_TYPES:
            raise ValueError(f"model type {model_type!r} declares no layer_types and is not a dense family "
                             f"the LoRA targets map ({', '.join(_DENSE_MODEL_TYPES)})")
        types = {"full_attention"}
    unknown = types - set(_SOFTMAX_LAYER_TYPES) - {"linear_attention"}
    if unknown:
        raise ValueError(f"layer types {sorted(unknown)} have no LoRA target mapping")
    if "linear_attention" not in types or ATTN_MODULES[0] not in targets:
        return targets
    return ATTN_MODULES + DELTANET_MODULES + tuple(m for m in targets if m not in ATTN_MODULES)


def lora_modules(train_attn: bool, train_mlp: bool, raw: Dict[str, Any]) -> Tuple[str, ...]:
    """The modules a LoRA with these flags adapts on the model whose raw config.json is `raw`, for the backends
    that put one LoRA pair on each module (verl, nemo_rl's DTensor path); automodel reads model_modules. Raises
    ValueError when in_proj_qkv is among them: Tinker's adapter has one pair per q/k/v slice of it."""
    modules = model_modules(flag_modules(train_attn, train_mlp), raw)
    if DELTANET_MODULES[0] in modules:
        raise ValueError("a LoRA on Qwen3.5's linear_attention layers has one pair per q/k/v slice of in_proj_qkv, "
                         "which only the automodel backend builds; use it, or train_attn=False to train the MLP")
    return modules
