"""VerlArgumentBuilder: the LoRA targets the verl model config carries for a create (the builder is plain Python,
so this runs where verl is not installed)."""
import json

import pytest

from tinkercloud.training.backends.verl.builder import VerlArgumentBuilder

# what routers/models.py passes: LoraConfig.dict()
LORA16 = {"rank": 16, "alpha": None, "dropout": 0.0, "seed": None,
          "train_unembed": True, "train_mlp": True, "train_attn": True}
# config.json as Llama-3.1-8B writes it, the fields the builder reads
LLAMA = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 131072}
# Qwen3.5-9B-Base: Gated DeltaNet layers beside full attention, in text_config
QWEN3_5 = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "max_position_embeddings": 262144,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
}}
# Qwen3-VL-8B-Instruct: a dense text tower in text_config that declares no layer_types, beside a vision tower
QWEN3_VL = {"architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl",
            "text_config": {"model_type": "qwen3_vl_text", "max_position_embeddings": 262144},
            "vision_config": {"model_type": "qwen3_vl"}}
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def _build(tmp_path, raw, lora_config):
    """The builder's args for a model whose directory holds `raw` as its config.json."""
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return VerlArgumentBuilder().build_args(str(tmp_path), num_gpus=4, lora_config=lora_config)


@pytest.mark.parametrize("raw, flags, targets", [
    (LLAMA, {}, ATTN + MLP),
    (LLAMA, {"train_mlp": False}, ATTN),
    (LLAMA, {"train_attn": False}, MLP),
    (QWEN3_5, {"train_attn": False}, MLP),
    (QWEN3_VL, {}, ATTN + MLP),
], ids=["llama", "llama-attn", "llama-mlp", "qwen3_5-mlp", "qwen3_vl"])
def test_lora_targets_follow_the_sdk_flags(tmp_path, raw, flags, targets):
    """Catches verl's LoRA ignoring train_attn and train_mlp: "all-linear" trained the MLP for an attention-only
    create, with no error. Catches Qwen3-VL refused: its text tower is dense and declares no layer_types. Catches an
    MLP-only LoRA on Qwen3.5 refused: its MLP is the adapter Tinker gives."""
    assert _build(tmp_path, raw, {**LORA16, **flags})["model"]["target_modules"] == targets


def test_lora_refuses_no_target(tmp_path):
    """Catches a LoRA with both flags off accepted: all-linear trained every linear module, with no error."""
    with pytest.raises(ValueError, match="trains neither attention nor MLP"):
        _build(tmp_path, LLAMA, {**LORA16, "train_attn": False, "train_mlp": False})


@pytest.mark.parametrize("flags", [{}, {"train_mlp": False}], ids=["attn-mlp", "attn"])
def test_lora_refuses_qwen3_5_attention(tmp_path, flags):
    """Catches one fused LoRA pair on Qwen3.5's in_proj_qkv, where Tinker's adapter has one pair per q/k/v slice:
    it trains, but not the adapter Tinker gives."""
    with pytest.raises(ValueError, match="only the automodel backend builds"):
        _build(tmp_path, QWEN3_5, {**LORA16, **flags})


def test_lora_alpha_zero_is_kept(tmp_path):
    """Catches `alpha or 32`: a create with alpha 0 trained at 32. A missing alpha staying 32 is #503, not this."""
    assert _build(tmp_path, LLAMA, {**LORA16, "alpha": 0})["model"]["lora_alpha"] == 0


def test_lora_refuses_a_model_with_no_known_targets(tmp_path):
    """Catches LoRA names guessed for a model family whose modules nothing here maps."""
    mistral = {"architectures": ["MistralForCausalLM"], "model_type": "mistral", "max_position_embeddings": 32768}
    with pytest.raises(ValueError, match="not a dense family"):
        _build(tmp_path, mistral, LORA16)
