"""LoraConfig -> LoraSpec: Tinker's target flags, alpha default, tenant seed."""
import pytest

from tinkercloud.training.backends.automodel.lora import ATTN_MODULES, MLP_MODULES, lora_spec, model_lora, tenant_seed
from tinkercloud.training.models.requests import LoraConfig


def test_defaults_target_attention_and_mlp_and_alpha_is_rank():
    spec = lora_spec(LoraConfig(rank=16), "adamw")
    assert spec.target_modules == ATTN_MODULES + MLP_MODULES
    assert (spec.rank, spec.alpha, spec.dropout) == (16, 16, 0.0)
    assert spec.signature == (16, 16, ATTN_MODULES + MLP_MODULES)


@pytest.mark.parametrize("attn,mlp,want", [(True, False, ATTN_MODULES), (False, True, MLP_MODULES)])
def test_flags_select_targets(attn, mlp, want):
    assert lora_spec(LoraConfig(rank=8, alpha=32, train_attn=attn, train_mlp=mlp), "adamw").target_modules == want


def test_train_unembed_is_accepted_and_not_applied():
    on = lora_spec(LoraConfig(rank=8, train_unembed=True), "adamw")
    off = lora_spec(LoraConfig(rank=8, train_unembed=False), "adamw")
    assert on == off


def test_rank_zero_and_no_targets_are_refused():
    with pytest.raises(ValueError, match="rank is 0"):
        lora_spec(LoraConfig(rank=0), "adamw")
    with pytest.raises(ValueError, match="neither attention nor MLP"):
        lora_spec(LoraConfig(rank=8, train_attn=False, train_mlp=False), "adamw")


def test_qwen3_5_keeps_its_in_proj_qkv_slices():
    """Catches the refusal of Qwen3.5's in_proj_qkv, which verl and nemo_rl's DTensor path make in lora_modules,
    moved into model_modules: automodel reads model_modules and is the backend that builds the per-slice pairs."""
    raw = {"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
    }}
    lora = model_lora(lora_spec(LoraConfig(rank=4), "adamw"), raw)
    assert lora.slices == (("in_proj_qkv", (2048, 2048, 4096)),)


def test_tenant_seed_is_the_request_seed_else_stable_per_model():
    assert tenant_seed("m1", 7) == 7
    assert tenant_seed("m1", None) == tenant_seed("m1", None) != tenant_seed("m2", None)
    assert 0 <= tenant_seed("m1", None) < 2**63
