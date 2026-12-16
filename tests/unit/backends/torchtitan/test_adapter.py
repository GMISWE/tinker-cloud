"""TorchTitan's LoRA parameter names <-> a Hugging Face PEFT adapter's keys."""
import ast
import importlib.util
import re
from pathlib import Path

import pytest
import torch

from tinkercloud.training.backends.torchtitan.adapter import ATTENTION, FEED_FORWARD, from_peft, hf_name, to_peft

NATIVE_LINEARS = [f"attention.{k}" for k in ATTENTION] + [f"feed_forward.{k}" for k in FEED_FORWARD]
RANK, IN, OUT = 4, 16, 8


def lora_state(layers=2):
    """A model's LoRA parameters under TorchTitan's names, every tensor distinct."""
    state, n = {}, 0
    for layer in range(layers):
        for linear in NATIVE_LINEARS:
            for factor, shape in (("a", (RANK, IN)), ("b", (OUT, RANK))):
                n += 1
                state[f"layers.{layer}.{linear}.lora_{factor}.weight"] = torch.full(shape, float(n))
    return state


def test_each_linear_maps_to_its_hugging_face_module():
    """Catches q, k and v swapped or w1 and w3 swapped: an adapter would load into the wrong projection and
    still have the right shapes."""
    assert hf_name("layers.3.attention.qkv_linear.wq.lora_a.weight") == "model.layers.3.self_attn.q_proj.lora_A.weight"
    assert hf_name("layers.3.attention.qkv_linear.wk.lora_b.weight") == "model.layers.3.self_attn.k_proj.lora_B.weight"
    assert hf_name("layers.3.attention.qkv_linear.wv.lora_a.weight") == "model.layers.3.self_attn.v_proj.lora_A.weight"
    assert hf_name("layers.3.attention.wo.lora_b.weight") == "model.layers.3.self_attn.o_proj.lora_B.weight"
    assert hf_name("layers.10.feed_forward.w1.lora_a.weight") == "model.layers.10.mlp.gate_proj.lora_A.weight"
    assert hf_name("layers.10.feed_forward.w3.lora_a.weight") == "model.layers.10.mlp.up_proj.lora_A.weight"
    assert hf_name("layers.10.feed_forward.w2.lora_b.weight") == "model.layers.10.mlp.down_proj.lora_B.weight"


def test_the_peft_key_has_the_prefix_and_a_compile_wrapper_is_dropped():
    """Catches a prefix lost or a wrapper segment left in a key: vLLM would find no module of that name."""
    state = {"layers.0._orig_mod.attention.wo.lora_a.weight": torch.zeros(RANK, IN)}
    assert list(to_peft(state)) == ["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"]


def test_the_round_trip_returns_every_tensor_unchanged():
    """Catches a mapping that is not its own inverse, a factor swapped, or a transpose slipped in."""
    state = lora_state()
    peft = to_peft(state)
    assert len(peft) == len(state) == 2 * 2 * len(NATIVE_LINEARS)
    back = from_peft(peft, state)
    assert set(back) == set(state)
    for name in state:
        assert torch.equal(back[name], state[name]), name
    assert all(tuple(peft[k].shape) in {(RANK, IN), (OUT, RANK)} for k in peft)   # A is [rank, in], B is [out, rank]


def test_a_factor_keeps_its_own_tensor_under_its_own_key():
    """Catches a mapping that is a bijection on names but pairs the tensors wrongly (A with B)."""
    state = lora_state(layers=1)
    peft = to_peft(state)
    key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    assert torch.equal(peft[key], state["layers.0.attention.qkv_linear.wq.lora_b.weight"])


@pytest.mark.parametrize("name", [
    "layers.0.attention.wq.lora_a.weight",               # not TorchTitan's name: the linear is under qkv_linear
    "layers.0.attention.qkv_linear.wq.weight",           # a base weight, not a LoRA factor
    "layers.0.feed_forward.routed_experts.w1_EFD",       # a mixture-of-experts weight: not served
    "layers.0.attention.q_norm.lora_a.weight",           # a norm layer
    "tok_embeddings.lora_a.weight",
])
def test_a_name_that_is_not_a_served_lora_factor_is_refused(name):
    """Catches a mapping that guesses: an unknown name must stop the export, not become a wrong PEFT key."""
    with pytest.raises(ValueError, match="not the LoRA factor"):
        hf_name(name)


def test_an_adapter_with_a_missing_or_an_unknown_key_is_refused_naming_both_counts():
    """Catches a load that fills only part of a model's LoRA, or silently drops a key it does not read."""
    state = lora_state(layers=1)
    peft = to_peft(state)
    short = dict(peft)
    dropped = "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"
    del short[dropped]
    with pytest.raises(ValueError, match=r"1 missing .*down_proj.*0 unknown"):
        from_peft(short, state)
    extra = {**peft, "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": torch.zeros(RANK, IN)}
    with pytest.raises(ValueError, match=r"0 missing .*1 unknown"):
        from_peft(extra, state)


def test_an_adapter_of_another_rank_is_refused_naming_the_key():
    """Catches an adapter of rank 8 loaded into a rank 4 model: the shapes disagree and a copy would fail late
    or broadcast."""
    state = lora_state(layers=1)
    peft = to_peft(state)
    key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    peft[key] = torch.zeros(2 * RANK, IN)
    with pytest.raises(ValueError, match=r"q_proj\.lora_A\.weight: shape \(8, 16\), but layers\.0\.attention\.qkv_linear\.wq\.lora_a\.weight is \(4, 16\)"):
        from_peft(peft, state)


def test_two_parameters_that_map_to_one_key_are_refused():
    """Catches a collision hidden by wrapper stripping: one tensor would overwrite the other in the export."""
    state = {"layers.0.attention.wo.lora_a.weight": torch.zeros(RANK, IN),
             "layers.0._orig_mod.attention.wo.lora_a.weight": torch.ones(RANK, IN)}
    with pytest.raises(ValueError, match="both map to"):
        to_peft(state)


def test_the_linear_tables_equal_torchtitans_own_map_minus_its_norms():
    """Catches the tables drifting from TorchTitan's Qwen3 state-dict adapter: parsed from its source when the
    source is present, skipped when it is not. Read as text: its PyTorch nightly is not importable on a CPU runner."""
    top = importlib.util.find_spec("torchtitan")     # locates the package without importing it
    source = None if top is None or top.origin is None else Path(top.origin).parent / "models/qwen3/state_dict_adapter.py"
    if source is None or not source.is_file():
        pytest.skip("torchtitan is not installed")
    tree = ast.parse(source.read_text())
    from_hf_map = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                       and any(getattr(t, "attr", None) == "from_hf_map" for t in n.targets))
    linears = {}
    for hf, native in from_hf_map.items():
        m = re.match(r"model\.layers\.\{\}\.(self_attn|mlp)\.([a-z_]+_proj)\.weight$", hf)
        if m and native:
            linears[native.replace("layers.{}.", "").rsplit(".weight", 1)[0]] = m.group(2)
    mine = {**{f"attention.{k}": v for k, v in ATTENTION.items()}, **{f"feed_forward.{k}": v for k, v in FEED_FORWARD.items()}}
    assert mine == linears

