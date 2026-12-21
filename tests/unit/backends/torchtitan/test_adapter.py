"""TorchTitan's fused LoRA parameters <-> a Hugging Face PEFT adapter's keys."""
import ast
import importlib.metadata
import importlib.util
import re
from pathlib import Path

import pytest
import torch

from tinkercloud.training.backends.torchtitan import adapter as adapter_module
from tinkercloud.training.backends.torchtitan.adapter import LOGICAL, QkvLayout, from_peft, hf_names, to_peft

# a small GQA layer: 2 KV heads, 3 query heads per KV head, head size 4: wqkv has 2 * (3 + 2) * 4 = 40 rows
LAYOUT = QkvLayout(heads_per_kv=3, head_dim=4)
N_KV, RANK, IN, FF = 2, 5, 16, 6
Q_ROWS, KV_ROWS = N_KV * LAYOUT.heads_per_kv * LAYOUT.head_dim, N_KV * LAYOUT.head_dim
QKV_ROWS = N_KV * LAYOUT.group * LAYOUT.head_dim
HIDDEN = Q_ROWS


def lora_state(layers=2, seed=0):
    """A model's LoRA parameters under TorchTitan's fused names, every value distinct."""
    g = torch.Generator().manual_seed(seed)
    def r(*shape):
        return torch.randn(*shape, generator=g)
    state = {}
    for n in range(layers):
        p = f"layers.{n}."
        state[p + "attention.qkv_linear.wqkv.lora_a.weight"] = r(RANK, IN)
        state[p + "attention.qkv_linear.wqkv.lora_b.weight"] = r(QKV_ROWS, RANK)
        state[p + "attention.wo.lora_a.weight"] = r(RANK, HIDDEN)
        state[p + "attention.wo.lora_b.weight"] = r(IN, RANK)
        state[p + "feed_forward.w13.lora_a.weight"] = r(RANK, IN)
        state[p + "feed_forward.w13.lora_b.weight"] = r(2, FF, RANK)
        state[p + "feed_forward.w2.lora_a.weight"] = r(RANK, FF)
        state[p + "feed_forward.w2.lora_b.weight"] = r(IN, RANK)
    return state


def test_a_fused_factor_names_the_logical_projections_it_splits_into():
    """Catches q, k and v or gate and up in the wrong order, and the unfused names TorchTitan v0.4.0 does not have."""
    assert hf_names("layers.3.attention.qkv_linear.wqkv.lora_a.weight") == tuple(
        f"model.layers.3.self_attn.{m}.lora_A.weight" for m in ("q_proj", "k_proj", "v_proj"))
    assert hf_names("layers.10.feed_forward.w13.lora_b.weight") == tuple(
        f"model.layers.10.mlp.{m}.lora_B.weight" for m in ("gate_proj", "up_proj"))
    assert hf_names("layers.0.attention.wo.lora_b.weight") == ("model.layers.0.self_attn.o_proj.lora_B.weight",)
    assert hf_names("layers.0.feed_forward.w2.lora_a.weight") == ("model.layers.0.mlp.down_proj.lora_A.weight",)


@pytest.mark.parametrize("name", [
    "layers.0.attention.qkv_linear.wq.lora_a.weight",    # the logical name: a v0.4.0 model has no such parameter
    "layers.0.feed_forward.w1.lora_a.weight",
    "layers.0.attention.qkv_linear.wqkv.weight",         # a base weight, not a LoRA factor
    "layers.0.feed_forward.routed_experts.w13.lora_a.weight",
    "tok_embeddings.lora_a.weight",
])
def test_a_name_that_is_not_a_fused_lora_factor_is_refused(name):
    """Catches a mapping that guesses: an unknown name must stop the export, not become a wrong PEFT key."""
    with pytest.raises(ValueError, match="not the LoRA factor of a fused"):
        hf_names(name)


def test_the_export_has_one_pair_per_logical_projection_with_the_shapes_peft_reads():
    """Catches an export that keeps the fused tensor: vLLM reads A as [rank, in] and B as [out, rank] per projection."""
    peft = to_peft(lora_state(layers=1), LAYOUT)
    assert len(peft) == 2 * 7                                    # q k v o gate up down, A and B each
    p = "base_model.model.model.layers.0."
    for proj, rows in (("q_proj", Q_ROWS), ("k_proj", KV_ROWS), ("v_proj", KV_ROWS)):
        assert tuple(peft[f"{p}self_attn.{proj}.lora_A.weight"].shape) == (RANK, IN)
        assert tuple(peft[f"{p}self_attn.{proj}.lora_B.weight"].shape) == (rows, RANK)
    for proj in ("gate_proj", "up_proj"):
        assert tuple(peft[f"{p}mlp.{proj}.lora_A.weight"].shape) == (RANK, IN)
        assert tuple(peft[f"{p}mlp.{proj}.lora_B.weight"].shape) == (FF, RANK)


def test_the_logical_deltas_add_up_to_the_fused_delta():
    """Catches a split that loses the LoRA's effect: B @ A of the fused pair, cut by output rows the way the base weight is,
    must equal each exported projection's B @ A. This is the property vLLM relies on, not just matching shapes."""
    state = lora_state(layers=1)
    peft = to_peft(state, LAYOUT)
    p = "base_model.model.model.layers.0."
    fused = state["layers.0.attention.qkv_linear.wqkv.lora_b.weight"] @ state["layers.0.attention.qkv_linear.wqkv.lora_a.weight"]
    grouped = fused.reshape(N_KV, LAYOUT.group, LAYOUT.head_dim, IN)
    want = {"q_proj": grouped[:, :LAYOUT.heads_per_kv].reshape(-1, IN), "k_proj": grouped[:, LAYOUT.heads_per_kv].reshape(-1, IN),
            "v_proj": grouped[:, LAYOUT.heads_per_kv + 1].reshape(-1, IN)}
    for proj, delta in want.items():
        got = peft[f"{p}self_attn.{proj}.lora_B.weight"] @ peft[f"{p}self_attn.{proj}.lora_A.weight"]
        torch.testing.assert_close(got, delta)
    w13 = state["layers.0.feed_forward.w13.lora_b.weight"] @ state["layers.0.feed_forward.w13.lora_a.weight"]   # [2, F, in]
    for index, proj in enumerate(("gate_proj", "up_proj")):
        got = peft[f"{p}mlp.{proj}.lora_B.weight"] @ peft[f"{p}mlp.{proj}.lora_A.weight"]
        torch.testing.assert_close(got, w13[index])


def test_the_query_rows_are_grouped_by_kv_head_not_three_contiguous_blocks():
    """Catches the contiguous split (the first third of B to q): TorchTitan lays wqkv out as [n_kv, h + 2, d], so
    with 2 KV heads the first query rows and the first key rows come from different 5-head groups."""
    state = {"layers.0.attention.qkv_linear.wqkv.lora_a.weight": torch.zeros(RANK, IN),
             "layers.0.attention.qkv_linear.wqkv.lora_b.weight": torch.arange(QKV_ROWS * RANK, dtype=torch.float32).reshape(QKV_ROWS, RANK)}
    b = state["layers.0.attention.qkv_linear.wqkv.lora_b.weight"]
    peft = to_peft(state, LAYOUT)
    key = "base_model.model.model.layers.0.self_attn.{}.lora_B.weight"
    d, h = LAYOUT.head_dim, LAYOUT.heads_per_kv
    group = (h + 2) * d
    assert torch.equal(peft[key.format("k_proj")][:d], b[h * d:(h + 1) * d])              # key of KV head 0
    assert torch.equal(peft[key.format("k_proj")][d:], b[group + h * d:group + (h + 1) * d])   # key of KV head 1
    assert torch.equal(peft[key.format("q_proj")][h * d:2 * h * d], b[group:group + h * d])    # queries of KV head 1
    assert not torch.equal(peft[key.format("q_proj")], b[:Q_ROWS])


def test_the_round_trip_returns_every_fused_tensor_unchanged():
    """Catches a split and a merge that are not inverses: the model would load a different LoRA than it saved."""
    state = lora_state()
    back = from_peft(to_peft(state, LAYOUT), state, LAYOUT)
    assert set(back) == set(state)
    for name in state:
        assert torch.equal(back[name], state[name]), name


def test_a_compile_wrapper_segment_is_dropped_from_the_key():
    """Catches a wrapper segment left in a key: vLLM would find no module of that name."""
    state = {"layers.0._orig_mod.attention.wo.lora_a.weight": torch.zeros(RANK, HIDDEN)}
    assert list(to_peft(state, LAYOUT)) == ["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"]


def test_an_adapter_whose_a_factors_differ_across_a_fused_projection_is_refused():
    """Catches an import that keeps one of three different A factors: a shared A cannot hold what vLLM's q, k and v
    adapters each trained, and the model would silently run a different LoRA."""
    state = lora_state(layers=1)
    peft = to_peft(state, LAYOUT)
    peft["base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight"] = torch.zeros(RANK, IN)
    with pytest.raises(ValueError, match=r"A factors of q_proj/k_proj/v_proj differ"):
        from_peft(peft, state, LAYOUT)
    peft = to_peft(state, LAYOUT)
    peft["base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"] = torch.zeros(RANK, IN)
    with pytest.raises(ValueError, match=r"A factors of gate_proj/up_proj differ"):
        from_peft(peft, state, LAYOUT)


def test_an_adapter_with_a_missing_or_an_unknown_key_is_refused_naming_both_counts():
    """Catches a load that fills only part of a model's LoRA, or silently drops a key it does not read."""
    state = lora_state(layers=1)
    peft = to_peft(state, LAYOUT)
    short = dict(peft)
    del short["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"]
    with pytest.raises(ValueError, match=r"1 missing .*down_proj.*0 unknown"):
        from_peft(short, state, LAYOUT)
    extra = {**peft, "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": torch.zeros(RANK, IN)}
    with pytest.raises(ValueError, match=r"0 missing .*1 unknown"):
        from_peft(extra, state, LAYOUT)


def test_an_adapter_of_another_rank_is_refused_naming_the_parameter():
    """Catches an adapter of rank 10 loaded into a rank 5 model: the merged shape disagrees with the parameter."""
    state = lora_state(layers=1)
    peft = to_peft(state, LAYOUT)
    for proj in ("q_proj", "k_proj", "v_proj"):
        peft[f"base_model.model.model.layers.0.self_attn.{proj}.lora_A.weight"] = torch.zeros(2 * RANK, IN)
    with pytest.raises(ValueError, match=r"layers\.0\.attention\.qkv_linear\.wqkv\.lora_a\.weight: the adapter's .* make shape \(10, 16\)"):
        from_peft(peft, state, LAYOUT)


def test_two_parameters_that_map_to_one_key_are_refused_on_both_paths():
    """Catches a collision hidden by wrapper stripping: one tensor would overwrite the other in the export, and the
    import would give both parameters the same tensor."""
    state = {"layers.0.attention.wo.lora_a.weight": torch.zeros(RANK, HIDDEN),
             "layers.0._orig_mod.attention.wo.lora_a.weight": torch.ones(RANK, HIDDEN)}
    with pytest.raises(ValueError, match="both map to"):
        to_peft(state, LAYOUT)
    one = {"base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": torch.zeros(RANK, HIDDEN)}
    with pytest.raises(ValueError, match="both map to 'base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight'"):
        from_peft(one, state, LAYOUT)


def test_a_b_factor_of_a_shape_the_fused_layer_cannot_have_is_refused():
    """Catches a wqkv B whose rows do not divide into KV-head groups, which would split into wrong heads."""
    bad = {"layers.0.attention.qkv_linear.wqkv.lora_b.weight": torch.zeros(QKV_ROWS + 1, RANK)}
    with pytest.raises(ValueError, match="not a multiple of"):
        to_peft(bad, LAYOUT)
    with pytest.raises(ValueError, match=r"w13 is \[2, F, rank\]"):
        to_peft({"layers.0.feed_forward.w13.lora_b.weight": torch.zeros(FF, RANK)}, LAYOUT)


def _torchtitan_source():
    top = importlib.util.find_spec("torchtitan")     # locates the package without importing it
    if top is None or top.origin is None:
        pytest.skip("torchtitan is not installed")
    dockerfile = Path(adapter_module.__file__).parent / "docker" / "Dockerfile"
    pinned = re.search(r"^ARG TORCHTITAN_VERSION=(\S+)$", dockerfile.read_text(), re.M).group(1)
    installed = importlib.metadata.version("torchtitan")
    if installed != pinned:   # another image's TorchTitan (NGC PyTorch ships 0.2.2): other source paths
        pytest.skip(f"torchtitan {installed} is installed; the mapping is written for {pinned}, the image's")
    return Path(top.origin).parent


def test_the_fused_names_and_the_stack_order_are_torchtitans():
    """Catches the tables drifting from the model: reads the source of TorchTitan's Qwen3 and its state-dict adapter
    as text (its PyTorch nightly does not import on a CPU runner). The first version of this test read
    `from_hf_map`, which names only the logical keys, and passed on names that do not exist."""
    root = _torchtitan_source()
    attention = (root / "models/common/attention/attention.py").read_text()
    feed_forward = (root / "models/common/feed_forward.py").read_text()
    decoder = (root / "models/qwen3/model.py").read_text()
    # the module path of each name: layers.<i>.attention.qkv_linear.wqkv and layers.<i>.feed_forward.w13
    assert "self.attention = config.attention.build()" in decoder
    assert "self.feed_forward = config.feed_forward.build()" in decoder
    assert "self.qkv_linear = config.qkv_linear.build()" in attention
    assert "self.wqkv = config.wqkv.build()" in attention and "self.wo = config.wo.build()" in attention
    assert "self.w13 = config.w13.build()" in feed_forward and "self.w2 = config.w2.build()" in feed_forward
    adapter = (root / "models/base/state_dict_adapter.py").read_text()
    stack = re.search(r'fused_key=f"\{prefix\}w13\.\{name\}",\s*logical_keys=\(\s*f"\{prefix\}w1\.\{name\}",\s*f"\{prefix\}w3\.\{name\}",\s*\),\s*dim=0', adapter)
    assert stack, "w13 is no longer unbound as (w1, w3) on dim 0"
    qkv = re.search(r"packed\[:, :heads_per_kv\].*?packed\[:, heads_per_kv\].*?packed\[:, heads_per_kv \+ 1\]", adapter, re.S)
    assert qkv, "wqkv is no longer split as [n_kv, heads_per_kv + 2, head_dim] with q, k, v in that order"
    assert LOGICAL["attention.qkv_linear.wqkv"] == ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
    assert LOGICAL["feed_forward.w13"] == ("mlp.gate_proj", "mlp.up_proj")
    from_hf = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse((root / "models/qwen3/state_dict_adapter.py").read_text()))
                   if isinstance(n, ast.Assign) and any(getattr(t, "attr", None) == "from_hf_map" for t in n.targets))
    assert from_hf["model.layers.{}.mlp.gate_proj.weight"] == "layers.{}.feed_forward.w1.weight"
    assert from_hf["model.layers.{}.mlp.up_proj.weight"] == "layers.{}.feed_forward.w3.weight"


def _torchtitan_methods():
    """TorchTitan's own `_split_qkv_linear`, `_merge_qkv_linear` and `_split_stacked_linear`, compiled from its source
    (the module itself does not import on a CPU runner) with stand-ins for DTensor, which no tensor here is."""
    source = (_torchtitan_source() / "models/base/state_dict_adapter.py").read_text()
    namespace = {"torch": torch, "DTensor": type("DTensor", (), {}), "Replicate": object, "Any": object}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in ("_split_qkv_linear", "_merge_qkv_linear", "_split_stacked_linear"):
            node.decorator_list = []
            module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
            exec(compile(module, node.name, "exec"), namespace)
    return namespace


def test_the_split_of_b_is_what_torchtitan_does_to_the_base_weight():
    """Catches a split that only agrees with this file's own reading of the layout: it applies TorchTitan's
    `_split_qkv_linear` and `_split_stacked_linear` to the fused B factor, as to the base weight, and compares."""
    ns = _torchtitan_methods()
    owner = type("Adapter", (), {"_qkv_linear_sharding": {}})()
    state = lora_state(layers=1, seed=7)
    peft = to_peft(state, LAYOUT)
    b = state["layers.0.attention.qkv_linear.wqkv.lora_b.weight"]
    theirs = {"wqkv.weight": b.clone()}
    ns["_split_qkv_linear"](owner, theirs, prefix="", head_dim=LAYOUT.head_dim, heads_per_kv=LAYOUT.heads_per_kv)
    p = "base_model.model.model.layers.0."
    assert torch.equal(peft[p + "self_attn.q_proj.lora_B.weight"], theirs["wq.weight"])
    assert torch.equal(peft[p + "self_attn.k_proj.lora_B.weight"], theirs["wk.weight"])
    assert torch.equal(peft[p + "self_attn.v_proj.lora_B.weight"], theirs["wv.weight"])
    stacked = {"w13.weight": state["layers.0.feed_forward.w13.lora_b.weight"].clone()}
    ns["_split_stacked_linear"](stacked, fused_key="w13.weight", logical_keys=("w1.weight", "w3.weight"), dim=0)
    assert torch.equal(peft[p + "mlp.gate_proj.lora_B.weight"], stacked["w1.weight"])
    assert torch.equal(peft[p + "mlp.up_proj.lora_B.weight"], stacked["w3.weight"])


def test_the_merge_of_b_is_what_torchtitan_does_to_the_logical_weights():
    """Catches a merge that is its own inverse but not TorchTitan's: `_merge_qkv_linear` packs q, k and v into the
    layout the model reads, so a B merged any other way would be a different LoRA."""
    ns = _torchtitan_methods()
    owner = type("Adapter", (), {"_qkv_linear_sharding": {}})()
    state = lora_state(layers=1, seed=9)
    peft = to_peft(state, LAYOUT)
    p = "base_model.model.model.layers.0.self_attn."
    logical = {"wq.weight": peft[p + "q_proj.lora_B.weight"].clone(), "wk.weight": peft[p + "k_proj.lora_B.weight"].clone(),
               "wv.weight": peft[p + "v_proj.lora_B.weight"].clone()}
    ns["_merge_qkv_linear"](owner, logical, prefix="", head_dim=LAYOUT.head_dim, heads_per_kv=LAYOUT.heads_per_kv)
    back = from_peft(peft, state, LAYOUT)
    assert torch.equal(back["layers.0.attention.qkv_linear.wqkv.lora_b.weight"], logical["wqkv.weight"])
