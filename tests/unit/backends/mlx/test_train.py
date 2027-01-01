"""The MLX backend trains LoRA on one Mac. A two-block toy model stands in for mlx-lm's Llama."""
import asyncio

import pytest

pytest.importorskip("mlx")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

from training.backends.base import BackendError
from training.backends.mlx.backend import MlxBackend
from training.backends.mlx.lora import lora_spec
from training.models.requests import AdamParams, Datum, ModelInput, TensorData


def _tensor(values, dtype):
    return TensorData.model_validate({"data": values, "shape": [len(values)], "dtype": dtype})


def _datum(tokens, targets, weights=None, logprobs=None, advantages=None):
    inputs = {"target_tokens": _tensor(targets, "int64")}
    if weights is not None:
        inputs["weights"] = _tensor(weights, "float32")
    if logprobs is not None:
        inputs["logprobs"] = _tensor(logprobs, "float32")
    if advantages is not None:
        inputs["advantages"] = _tensor(advantages, "float32")
    return Datum(model_input=ModelInput(tokens=tokens), loss_fn_inputs=inputs)


class _Attn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)


class _MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up_proj = nn.Linear(dim, dim, bias=False)


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_attn = _Attn(dim)
        self.mlp = _MLP(dim)


class _Tiny(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.embed = nn.Embedding(16, dim)
        self.layers = [_Block(dim), _Block(dim)]
        self.lm_head = nn.Linear(dim, 16, bias=False)

    def __call__(self, token_ids):
        hidden = self.embed(token_ids)
        for layer in self.layers:
            hidden = hidden + layer.self_attn.q_proj(hidden)
            hidden = hidden + layer.mlp.up_proj(hidden)
        return self.lm_head(hidden)


class _Tok:
    """The two things the backend asks of mlx-lm's tokenizer wrapper. Token 15 is EOS; id i decodes to a letter."""
    eos_token_ids = {15}

    def decode(self, ids):
        return "".join(chr(ord("a") + i) for i in ids)


def _open():
    mx.random.seed(0)
    backend = MlxBackend()
    spec = lora_spec({"rank": 4, "alpha": 8, "train_unembed": False})
    handle = backend.open_model("m", _Tiny(), _Tok(), spec, "tiny", 32)
    return backend, handle


def _factors(handle):
    """Each LoRA layer's A factor by path; B starts at 0."""
    return {path: np.array(module.lora_a) for path, module in handle.model.named_modules()
            if isinstance(module, (LoRALinear, LoRAEmbedding))}


def _open_seeded(model_id, model, seed, process_seed, **lora):
    mx.random.seed(process_seed)   # where MLX's global generator stands when the model is created
    spec = lora_spec({"rank": 4, "alpha": 8, "seed": seed, **lora})
    return MlxBackend().open_model(model_id, model, _Tok(), spec, "tiny", 32)


def test_a_lora_without_a_seed_starts_from_its_model_id():
    """Catches a create without a seed that draws from the global generator: with no seed the factors come from
    the model id, as automodel's tenant_seed derives it."""
    first = _factors(_open_seeded("m1", _Tiny(), None, 1))
    same = _factors(_open_seeded("m1", _Tiny(), None, 2))
    other = _factors(_open_seeded("m2", _Tiny(), None, 1))
    assert all(np.array_equal(first[path], same[path]) for path in first)
    assert not any(np.array_equal(first[path], other[path]) for path in first)


def test_a_layers_factor_does_not_depend_on_which_other_layers_are_adapted():
    """Catches keys handed out by position (a split of the seed into one key per adapted layer): a model that
    also adapts its unembedding would start every other layer from different factors."""
    every = _factors(_open_seeded("m", _Tiny(), 3, 1))
    fewer = _factors(_open_seeded("m", _Tiny(), 3, 1, train_unembed=False))
    assert fewer.keys() < every.keys()
    assert all(np.array_equal(fewer[path], every[path]) for path in fewer)


def test_rank_zero_is_refused_and_the_unembedding_trains_by_default():
    with pytest.raises(BackendError, match="full fine-tuning"):
        lora_spec({"rank": 0})
    spec = lora_spec({"rank": 4, "alpha": None})
    assert spec.train_unembed is True
    assert spec.alpha == 4 and spec.scale == 1


def test_train_unembed_adapts_lm_head():
    on = MlxBackend().open_model("on", _Tiny(), _Tok(), lora_spec({"rank": 4, "alpha": 8}), "tiny", 32)
    off = MlxBackend().open_model("off", _Tiny(), _Tok(), lora_spec({"rank": 4, "alpha": 8, "train_unembed": False}), "tiny", 32)
    assert isinstance(on.model.lm_head, LoRALinear)
    assert on.model.lm_head.scale == 8 / 4
    assert sorted(key for key, _ in tree_flatten(on.model.lm_head.trainable_parameters())) == ["lora_a", "lora_b"]
    assert type(off.model.lm_head) is nn.Linear


def test_a_proto_int64_target_has_a_finite_loss():
    backend, handle = _open()
    tokens = [1, 2, 3, 4]
    data = [Datum(
        model_input=ModelInput(tokens=tokens),
        loss_fn_inputs={
            "target_tokens": TensorData.model_validate({"data": np.array(tokens, dtype=np.int64), "dtype": "int64"}),
            "weights": TensorData.model_validate({"data": np.ones(4, dtype=np.float32), "dtype": "float32"}),
        },
    )]
    loss = asyncio.run(backend.forward(handle, data, "cross_entropy"))["loss"]
    assert loss == loss and loss > 0


def test_every_block_is_adapted_and_the_scale_is_alpha_over_rank():
    _backend, handle = _open()
    for layer in handle.model.layers:
        assert isinstance(layer.self_attn.q_proj, LoRALinear)
        assert isinstance(layer.mlp.up_proj, LoRALinear)
        assert layer.self_attn.q_proj.scale == 2.0


def test_cross_entropy_falls_and_the_base_weight_stays():
    backend, handle = _open()
    base = np.array(handle.model.layers[0].self_attn.q_proj.linear.weight)
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]
    params = AdamParams(learning_rate=1e-2)

    async def run():
        first = (await backend.forward(handle, data, "cross_entropy"))["loss"]
        for _ in range(12):
            await backend.forward_backward(handle, data, "cross_entropy")
            await backend.apply_optimizer_step(handle, params)
        last = (await backend.forward(handle, data, "cross_entropy"))["loss"]
        return first, last

    first, last = asyncio.run(run())
    assert last < first
    assert np.allclose(base, np.array(handle.model.layers[0].self_attn.q_proj.linear.weight))
    assert float(mx.sum(mx.abs(handle.model.layers[0].self_attn.q_proj.lora_b))) > 0


def test_two_passes_accumulate_before_the_step():
    # Adam's first step is about learning_rate * sign(grad), so a doubled grad
    # does not move the weight twice as far. The grad norm does double.
    data = [_datum([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1])]
    params = AdamParams(learning_rate=1e-2)

    async def norm(passes):
        backend, handle = _open()
        for _ in range(passes):
            await backend.forward_backward(handle, data, "cross_entropy")
        return (await backend.apply_optimizer_step(handle, params))["grad_norm"]

    one, two = asyncio.run(norm(1)), asyncio.run(norm(2))
    assert two == pytest.approx(2 * one, rel=1e-4)


def test_an_empty_pass_is_answered_and_leaves_nothing_to_step():
    """Catches an empty pass counted as a zero gradient (the step then moves the adapter by the momentum of the
    step before), and one refused instead of answered."""
    backend, handle = _open()
    data = [_datum([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1])]

    def adapter():
        return [np.array(value) for _, value in tree_flatten(handle.model.trainable_parameters())]

    async def run():
        await backend.forward_backward(handle, data, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-2))
        before = adapter()
        result = await backend.forward_backward(handle, [], "cross_entropy")
        assert result["loss_fn_outputs"] == [] and result["metrics"]["loss:sum"] == 0.0
        with pytest.raises(BackendError, match="no gradients to step"):
            await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-2))
        return before

    before = asyncio.run(run())
    assert all(np.array_equal(b, a) for b, a in zip(before, adapter(), strict=True))
    assert handle.weight_version == 1


def test_an_empty_pass_keeps_the_gradients_of_the_pass_before_it():
    """Catches an empty pass that clears what is accumulated: the step after it would be refused."""
    data = [_datum([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1])]

    async def stepped(*passes):
        backend, handle = _open()
        for batch in passes:
            await backend.forward_backward(handle, batch, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-2))
        return [np.array(value) for _, value in tree_flatten(handle.model.trainable_parameters())]

    alone, with_empty = asyncio.run(stepped(data)), asyncio.run(stepped(data, []))
    assert all(np.array_equal(a, b) for a, b in zip(alone, with_empty, strict=True))


def test_an_adapter_round_trips(tmp_path):
    backend, handle = _open()
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]

    async def run():
        await backend.forward_backward(handle, data, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=0.2))
        await backend.save_checkpoint(handle, tmp_path, step=1)
        fresh = backend.open_model("n", _Tiny(), _Tok(), handle.spec, "tiny", 32)
        await backend.load_checkpoint(fresh, tmp_path, optimizer=True)
        return handle, fresh

    saved, loaded = asyncio.run(run())
    assert np.allclose(
        np.array(saved.model.layers[1].self_attn.q_proj.lora_a),
        np.array(loaded.model.layers[1].self_attn.q_proj.lora_a),
    )
    from safetensors.numpy import load_file
    stored = load_file(tmp_path / "hf_adapter" / "adapter_model.safetensors")
    key = "base_model.model.layers.1.self_attn.q_proj.lora_A.weight"
    assert stored[key].shape == (4, 8)
    assert np.allclose(stored[key], np.array(saved.model.layers[1].self_attn.q_proj.lora_a).T)
    assert (tmp_path / "hf_adapter" / "adapter_config.json").is_file()
    assert (tmp_path / "hf_adapter" / "adapter_model.safetensors").is_file()


def test_ppo_reports_its_clip_range_and_sample_draws_the_requested_tokens():
    backend, handle = _open()
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], logprobs=[-0.1, -0.2, -0.1, -0.2], advantages=[1, 0, -1, 0.5])]

    async def run():
        result = await backend.forward_backward(handle, data, "ppo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2})
        sampled = await backend.sample(
            handle, "r", [1, 2], 2, {"max_tokens": 3, "temperature": 0, "seed": 1, "stop_token_ids": [7]},
        )
        return result, sampled

    result, sampled = asyncio.run(run())
    assert result["metrics"]["clip_low_threshold:unique"] == 0.8
    assert len(sampled["sequences"]) == 2
    assert 1 <= len(sampled["sequences"][0]["tokens"]) <= 3


def _saved(tmp_path, spec):
    backend = MlxBackend()
    handle = backend.open_model("m", _Tiny(), _Tok(), lora_spec(spec), "tiny", 32)
    asyncio.run(backend.save_checkpoint(handle, tmp_path, step=1))
    return backend


def test_an_adapter_of_another_rank_is_refused(tmp_path):
    # the defect: the rank-8 model takes the rank-4 factors, trains at rank 4, and exports them under r=8
    backend = _saved(tmp_path, {"rank": 4, "alpha": 8, "train_unembed": False})
    fresh = backend.open_model("n", _Tiny(), _Tok(), lora_spec({"rank": 8, "alpha": 8, "train_unembed": False}), "tiny", 32)
    with pytest.raises(BackendError) as refused:
        asyncio.run(backend.load_checkpoint(fresh, tmp_path))
    assert str(refused.value) == (
        "[mlx] load_checkpoint: base_model.model.layers.0.mlp.up_proj.lora_A.weight has shape [4, 8] in the "
        "adapter and [8, 8] in this model")


def test_an_adapter_of_layers_the_model_does_not_adapt_is_refused_and_sets_nothing(tmp_path):
    # the defect: the attention-only model takes the attention factors and drops the MLP ones without an error;
    # a check after the factors are set leaves the refused adapter's attention factors in the model
    backend = _saved(tmp_path, {"rank": 4, "alpha": 8, "train_unembed": False})
    fresh = backend.open_model(
        "n", _Tiny(), _Tok(), lora_spec({"rank": 4, "alpha": 8, "train_mlp": False, "train_unembed": False}), "tiny", 32)
    before = np.array(fresh.model.layers[0].self_attn.q_proj.lora_a)
    with pytest.raises(BackendError) as refused:
        asyncio.run(backend.load_checkpoint(fresh, tmp_path))
    assert str(refused.value) == (
        "[mlx] load_checkpoint: the adapter holds 4 keys this model does not read; the first is "
        "base_model.model.layers.0.mlp.up_proj.lora_A.weight")
    assert np.array_equal(np.array(fresh.model.layers[0].self_attn.q_proj.lora_a), before)
