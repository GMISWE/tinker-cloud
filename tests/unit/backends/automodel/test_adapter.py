"""adapter.py on the filesystem: the PEFT pair and the AdamW state file a
checkpoint root holds, their keys and shapes, and the swap-in that keeps a
reader from seeing a half-written directory."""
import json
import re

import pytest
import torch
from safetensors.torch import load_file

from tinkercloud.training.backends.automodel import adapter as am
from tinkercloud.training.backends.automodel.lora import LoraSpec
from tinkercloud.training.checkpoints import interchange as ci

LORA = LoraSpec(rank=4, alpha=8, target_modules=("q_proj",), dropout=0.0, optimizer="adamw")
A = "model.layers.0.self_attn.q_proj.lora_A.weight"
B = "model._orig_mod.layers.0.self_attn.q_proj.lora_B.weight"
SHAPES = {A: torch.Size([4, 8]), B: torch.Size([8, 4])}   # the model's LoRA parameters: hidden size 8


def test_peft_adapter_is_the_interchange_layout(tmp_path):
    state = {A: torch.ones(4, 8), B: torch.zeros(8, 4)}
    am.write_peft_adapter(state, LORA, "base/model", tmp_path / "hf_adapter")
    assert ci.find_hf_adapter(str(tmp_path)) == str(tmp_path / "hf_adapter")
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    assert set(weights) == {ci.PEFT_PREFIX + A, ci.PEFT_PREFIX + "model.layers.0.self_attn.q_proj.lora_B.weight"}
    config = json.loads((tmp_path / "hf_adapter" / ci.ADAPTER_CONFIG_FILE).read_text())
    assert (config["r"], config["lora_alpha"], config["target_modules"]) == (4, 8, ["q_proj"])
    assert not (tmp_path / "hf_adapter.tmp").exists()


def test_adam_state_round_trips_keyed_as_the_adapter(tmp_path):
    key = am.peft_key(A)
    state = {key: {"exp_avg": torch.full((4, 8), 0.5), "exp_avg_sq": torch.full((4, 8), 0.25), "step": torch.tensor(3.0)}}
    am.write_optimizer_state("adamw", state, tmp_path / "optimizer")
    flat = load_file(str(tmp_path / "optimizer" / am.OPTIMIZER_FILES["adamw"]))
    assert set(flat) == {f"{key}.exp_avg", f"{key}.exp_avg_sq", f"{key}.step"}
    family, back = am.read_optimizer_state(tmp_path / "optimizer", {A: SHAPES[A]})
    assert family == "adamw"
    assert set(back) == {key} and all(torch.equal(back[key][f], state[key][f]) for f in am.STATE_KEYS["adamw"])
    # before the first step: a file with no tensors, read back as no state
    am.write_optimizer_state("adamw", {}, tmp_path / "optimizer")
    assert am.read_optimizer_state(tmp_path / "optimizer", SHAPES) == ("adamw", {})


def test_adam_state_file_with_a_foreign_key_is_refused(tmp_path):
    from safetensors.torch import save_file
    (tmp_path / "optimizer").mkdir()
    save_file({"exp_avg": torch.zeros(1)}, str(tmp_path / "optimizer" / am.OPTIMIZER_FILES["adamw"]))
    with pytest.raises(ValueError, match="is not <PEFT key>"):
        am.read_optimizer_state(tmp_path / "optimizer", SHAPES)
    save_file({f"{am.peft_key(A)}.exp_avg": torch.zeros(1)}, str(tmp_path / "optimizer" / am.OPTIMIZER_FILES["adamw"]))
    with pytest.raises(ValueError, match="has fields"):
        am.read_optimizer_state(tmp_path / "optimizer", SHAPES)


def test_an_adapter_of_another_base_model_is_refused_by_shape():
    """Another base model's adapter has this model's keys when its modules are named alike
    (Qwen2.5-1.5B and Qwen2.5-7B both have 28 layers of the same projections), with other
    shapes. from_peft compared keys only, so the worker's copy raised mid-load, after earlier
    parameters were overwritten, and the backend tore down the group of every tenant."""
    a, b = am.peft_key(A), am.peft_key(B)
    narrow = {a: torch.ones(4, 6), b: torch.zeros(6, 4)}   # hidden size 6
    with pytest.raises(ValueError, match=re.escape(f"{a}: shape (4, 6) in the checkpoint, (4, 8) in this model")):
        am.from_peft(narrow, SHAPES, LORA)
    with pytest.raises(ValueError, match=re.escape(f"{b}: shape (6, 4) in the checkpoint, (8, 4) in this model")):
        am.from_peft({**narrow, a: torch.ones(4, 8)}, SHAPES, LORA)   # every tensor is held, not the first only
    fits = {a: torch.ones(4, 8), b: torch.zeros(8, 4)}
    back = am.from_peft(fits, SHAPES, LORA)
    assert back.keys() == fits.keys() and all(torch.equal(back[k], fits[k]) for k in fits)


def test_adam_state_of_other_parameters_or_shapes_is_refused(tmp_path):
    """The state is copied after the weights and stored as the file holds it, so state of
    another model's shapes was stored without error, for the tenant's next step to fail on (a
    failed step releases the group). Every field is held to its parameter's shape, the scalar
    step to (); the key check, which the worker made, is here with the shapes it guards."""
    a, b = am.peft_key(A), am.peft_key(B)
    good = {a: {"exp_avg": torch.zeros(4, 8), "exp_avg_sq": torch.zeros(4, 8), "step": torch.tensor(1.0)},
            b: {"exp_avg": torch.zeros(8, 4), "exp_avg_sq": torch.zeros(8, 4), "step": torch.tensor(1.0)}}
    for key, field, wrong in ((a, "exp_avg_sq", torch.zeros(4, 6)), (b, "exp_avg", torch.zeros(6, 4)),
                              (a, "step", torch.tensor([1.0]))):
        am.write_optimizer_state("adamw", {**good, key: {**good[key], field: wrong}}, tmp_path / "optimizer")
        with pytest.raises(ValueError, match=re.escape(f"{key}.{field}: shape {tuple(wrong.shape)} in the checkpoint, ")):
            am.read_optimizer_state(tmp_path / "optimizer", SHAPES)
    am.write_optimizer_state("adamw", {a: good[a]}, tmp_path / "optimizer")
    with pytest.raises(ValueError, match="optimizer state keys are not this model's LoRA parameters: 1 missing"):
        am.read_optimizer_state(tmp_path / "optimizer", SHAPES)
    am.write_optimizer_state("adamw", good, tmp_path / "optimizer")
    with pytest.raises(ValueError, match="optimizer state keys are not this model's LoRA parameters: 0 missing .* 1 unknown"):
        am.read_optimizer_state(tmp_path / "optimizer", {A: SHAPES[A]})
    family, back = am.read_optimizer_state(tmp_path / "optimizer", SHAPES)
    assert family == "adamw" and back.keys() == good.keys()
