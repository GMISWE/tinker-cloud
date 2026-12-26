"""The PEFT export of a model with a per-slice module: one standard adapter of rank
k·r and alpha k·α (k = the most slices a module has), the sliced module's A stacked and
its B block-diagonal, every other module zero-padded; it applies the trainer's own
deltas, and reads back into the per-slice parameters of their shapes."""
import json
import re

import pytest
import torch
from safetensors.torch import load_file

from tinkercloud.training.backends.automodel import adapter as am
from tinkercloud.training.backends.automodel.lora import LoraSpec, spec_mismatch
from tinkercloud.training.checkpoints import interchange as ci

WIDTHS = (3, 3, 5)
IN = 8
LORA = LoraSpec(rank=2, alpha=4, target_modules=("q_proj", "in_proj_qkv", "in_proj_z"), dropout=0.0,
                optimizer="adamw", slices=(("in_proj_qkv", WIDTHS),))
QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv"
Z = "model.language_model.layers.0.linear_attn.in_proj_z"
Q = "model.language_model.layers.3.self_attn.q_proj"


def _state() -> dict:
    torch.manual_seed(0)
    state = {f"{Z}.lora_A.weight": torch.randn(2, IN), f"{Z}.lora_B.weight": torch.randn(6, 2),
             f"{Q}.lora_A.weight": torch.randn(2, IN), f"{Q}.lora_B.weight": torch.randn(4, 2)}
    for i, w in enumerate(WIDTHS):
        state[f"{QKV}.lora_A.{i}.weight"] = torch.randn(2, IN)
        state[f"{QKV}.lora_B.{i}.weight"] = torch.randn(w, 2)
    return state


def _shapes(state: dict) -> dict:
    """{parameter name: shape}: what from_peft reads an adapter back into."""
    return {n: t.shape for n, t in state.items()}


def _trainer_delta(state: dict, module: str) -> torch.Tensor:
    s = LORA.alpha / LORA.rank
    if f"{module}.lora_A.weight" in state:
        return s * state[f"{module}.lora_B.weight"] @ state[f"{module}.lora_A.weight"]
    return s * torch.cat([state[f"{module}.lora_B.{i}.weight"] @ state[f"{module}.lora_A.{i}.weight"]
                          for i in range(len(WIDTHS))])


def test_sliced_export_is_rank_kr_and_applies_the_trainers_deltas(tmp_path):
    state = _state()
    am.write_peft_adapter(state, LORA, "base/model", tmp_path / "hf_adapter")
    config = json.loads((tmp_path / "hf_adapter" / ci.ADAPTER_CONFIG_FILE).read_text())
    assert (config["r"], config["lora_alpha"]) == (6, 12)
    assert set(config["target_modules"]) == {"q_proj", "in_proj_qkv", "in_proj_z"}
    assert spec_mismatch(config, LORA) is None
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    p = ci.PEFT_PREFIX
    assert set(weights) == {f"{p}{m}.lora_{f}.weight" for m in (QKV, Z, Q) for f in "AB"}

    a, b = weights[f"{p}{QKV}.lora_A.weight"], weights[f"{p}{QKV}.lora_B.weight"]
    assert a.shape == (6, IN) and b.shape == (sum(WIDTHS), 6)
    assert torch.equal(a, torch.cat([state[f"{QKV}.lora_A.{i}.weight"] for i in range(3)]))
    row = 0
    for i, w in enumerate(WIDTHS):   # block i: slice i's rows, rank columns 2i:2i+2; zero elsewhere
        block = torch.zeros(w, 6)
        block[:, 2 * i:2 * i + 2] = state[f"{QKV}.lora_B.{i}.weight"]
        assert torch.equal(b[row:row + w], block)
        row += w
    for m in (Z, Q):   # zero-padded from rank 2 to 6
        assert weights[f"{p}{m}.lora_A.weight"].shape == (6, IN)
        assert torch.count_nonzero(weights[f"{p}{m}.lora_A.weight"][2:]) == 0
        assert torch.count_nonzero(weights[f"{p}{m}.lora_B.weight"][:, 2:]) == 0

    s = config["lora_alpha"] / config["r"]
    for m in (QKV, Z, Q):
        exported = s * weights[f"{p}{m}.lora_B.weight"] @ weights[f"{p}{m}.lora_A.weight"]
        assert (exported - _trainer_delta(state, m)).abs().max().item() <= 1e-6, m


def test_sliced_export_reads_back_into_the_per_slice_parameters(tmp_path):
    state = _state()
    am.write_peft_adapter(state, LORA, "base/model", tmp_path / "hf_adapter")
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    back = am.from_peft(weights, _shapes(state), LORA)
    assert set(back) == {am.peft_key(n) for n in state}
    assert all(torch.equal(back[am.peft_key(n)], t) for n, t in state.items())


def test_an_adapter_the_slices_cannot_hold_is_refused(tmp_path):
    state = _state()
    am.write_peft_adapter(state, LORA, "base/model", tmp_path / "hf_adapter")
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    p = ci.PEFT_PREFIX
    off_block = dict(weights)
    off_block[f"{p}{QKV}.lora_B.weight"] = off_block[f"{p}{QKV}.lora_B.weight"].clone()
    off_block[f"{p}{QKV}.lora_B.weight"][0, 5] = 1.0   # q's row, v's rank columns
    with pytest.raises(ValueError, match="in_proj_qkv"):
        am.from_peft(off_block, _shapes(state), LORA)
    padded = dict(weights)
    padded[f"{p}{Z}.lora_A.weight"] = padded[f"{p}{Z}.lora_A.weight"].clone()
    padded[f"{p}{Z}.lora_A.weight"][4] = 1.0   # a padding row
    with pytest.raises(ValueError, match="in_proj_z"):
        am.from_peft(padded, _shapes(state), LORA)


def test_a_sliced_adapter_of_another_hidden_size_is_refused(tmp_path):
    """An adapter exported for this LoRA by a model of another hidden size has this model's
    keys, export rank and slice blocks: from_peft cut it into per-slice tensors of the wrong
    shape, and the worker's copy of them raised mid-load. The cut tensors are held to their
    parameters' shapes."""
    state = _state()
    other = {n: torch.randn(t.shape[0], IN - 2) if ".lora_A." in n else t for n, t in state.items()}
    am.write_peft_adapter(other, LORA, "base/other", tmp_path / "hf_adapter")
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    first = am.peft_key(f"{Z}.lora_A.weight")   # the first parameter in the model's order
    with pytest.raises(ValueError, match=re.escape(f"{first}: shape (2, {IN - 2}) in the checkpoint, (2, {IN}) in this model")):
        am.from_peft(weights, _shapes(state), LORA)


@pytest.mark.parametrize("extra", [0.0, 1.0])
def test_extra_rows_in_a_sliced_b_are_a_shape_mismatch_even_when_zero(extra):
    """Checking the reconstructed blocks alone either lost the extra rows or blamed their contents."""
    state = _state()
    weights = am.to_peft(state, LORA)
    key = am.peft_key(f"{QKV}.lora_B.weight")
    weights[key] = torch.cat([weights[key], torch.full((1, LORA.export_rank), extra)])
    with pytest.raises(ValueError, match=re.escape(f"{key}: shape (12, 6) in the checkpoint, (11, 6) in this model")):
        am.from_peft(weights, _shapes(state), LORA)


@pytest.mark.parametrize(("factor", "dims"), [("A", "A is 1-D and B 2-D"), ("B", "A is 2-D and B 1-D")])
def test_a_sliced_factor_that_is_not_2_d_is_refused(factor, dims):
    """The rank check read a.shape[0] and b.shape[1] before any shape check, so a 1-D factor
    raised an IndexError, which the worker does not turn into StateMismatch."""
    state = _state()
    weights = am.to_peft(state, LORA)
    key = am.peft_key(f"{QKV}.lora_{factor}.weight")
    weights[key] = weights[key].flatten()
    with pytest.raises(ValueError, match=re.escape(f"{am.peft_key(QKV)}: {dims}, not 2-D")):
        am.from_peft(weights, _shapes(state), LORA)


def test_an_adapter_without_slices_exports_rank_r(tmp_path):
    plain = LoraSpec(rank=2, alpha=4, target_modules=("q_proj",), dropout=0.0, optimizer="adamw")
    state = {f"{Q}.lora_A.weight": torch.randn(2, IN), f"{Q}.lora_B.weight": torch.randn(4, 2)}
    am.write_peft_adapter(state, plain, "base/model", tmp_path / "hf_adapter")
    config = json.loads((tmp_path / "hf_adapter" / ci.ADAPTER_CONFIG_FILE).read_text())
    assert (config["r"], config["lora_alpha"]) == (2, 4)
    weights = load_file(str(tmp_path / "hf_adapter" / ci.ADAPTER_WEIGHTS_FILE))
    assert all(torch.equal(weights[am.peft_key(n)], t) for n, t in state.items())
    assert {am.peft_key(n): t for n, t in state.items()}.keys() == am.from_peft(weights, _shapes(state), plain).keys()


def test_an_adapter_alpha_past_float_range_is_a_mismatch():
    """A valid JSON integer must be reported by field, not overflow while comparing it."""
    alpha = int("1" * 400)
    config = json.loads(json.dumps({"r": LORA.export_rank, "lora_alpha": alpha,
                                    "target_modules": list(LORA.target_modules)}))
    assert spec_mismatch(config, LORA) == f"lora_alpha: {alpha} vs {LORA.export_alpha}"


def test_an_adapter_alpha_equal_as_a_float_still_fits():
    """Comparing numeric values must not reject a float spelling of the exported integer alpha."""
    config = {"r": LORA.export_rank, "lora_alpha": float(LORA.export_alpha),
              "target_modules": list(LORA.target_modules)}
    assert spec_mismatch(config, LORA) is None
