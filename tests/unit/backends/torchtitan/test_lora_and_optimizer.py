import json

import pytest
import torch
from pydantic import ValidationError

from tinkercloud.training.backends.torchtitan.lora import lora_spec, write_adapter_config
from tinkercloud.training.backends.torchtitan.optimizer import read_adamw_state, write_adamw_state

_KEY = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


def test_defaults_are_full_finetune_and_the_unembedding_is_not_a_target():
    spec = lora_spec(None)
    assert (spec.rank, spec.alpha, spec.train_unembed) == (0, 0, True)
    assert spec.target_modules == ()
    with pytest.raises(ValueError, match="no LoRA scale"):
        _ = spec.scale


def test_alpha_defaults_to_rank_and_a_bad_dropout_is_rejected():
    spec = lora_spec({"rank": 8, "train_mlp": False})
    assert spec.alpha == 8
    assert spec.scale == 1
    assert spec.target_modules == ("q_proj", "k_proj", "v_proj", "o_proj")
    with pytest.raises(ValidationError):
        lora_spec({"rank": 4, "dropout": 1.5})


def test_a_lora_that_trains_neither_attention_nor_mlp_is_rejected():
    """Catches a LoRA with no parameters accepted, which the other backends refuse at create."""
    with pytest.raises(ValueError, match="trains neither attention nor MLP"):
        lora_spec({"rank": 8, "train_attn": False, "train_mlp": False})
    assert lora_spec({"rank": 0, "train_attn": False, "train_mlp": False}).target_modules == ()


def test_adapter_config_records_rank_alpha_and_targets(tmp_path):
    spec = lora_spec({"rank": 8, "alpha": 16, "train_unembed": True})
    write_adapter_config(tmp_path, spec, "Qwen/Qwen2.5-0.5B")
    config = json.loads((tmp_path / "hf_adapter" / "adapter_config.json").read_text())
    assert config["r"] == 8
    assert config["lora_alpha"] == 16
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-0.5B"
    assert "lm_head" not in config["target_modules"]
    assert config["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    with pytest.raises(ValueError, match="no adapter config"):
        write_adapter_config(tmp_path, lora_spec(None), "Qwen/Qwen2.5-0.5B")


def test_adamw_state_round_trips_and_an_empty_file_reads_back_empty(tmp_path):
    state = {_KEY: {
        "exp_avg": torch.tensor([1.0, 2.0]),
        "exp_avg_sq": torch.tensor([3.0, 4.0]),
        "step": torch.tensor(7),
    }}
    write_adamw_state(tmp_path, state)
    got = read_adamw_state(tmp_path)
    assert torch.equal(got[_KEY]["exp_avg"], torch.tensor([1.0, 2.0]))
    assert torch.equal(got[_KEY]["exp_avg_sq"], torch.tensor([3.0, 4.0]))
    assert got[_KEY]["step"].item() == 7

    empty = tmp_path / "empty"
    write_adamw_state(empty, {})
    assert read_adamw_state(empty) == {}
    assert (empty / "optimizer" / "adamw.safetensors").is_file()


def test_a_state_entry_must_carry_all_three_fields(tmp_path):
    with pytest.raises(ValueError, match="exp_avg"):
        write_adamw_state(tmp_path, {_KEY: {"exp_avg": torch.tensor([1.0]), "step": torch.tensor(1)}})
