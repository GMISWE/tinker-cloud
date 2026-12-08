"""The MLX backend trains LoRA on one Mac. A two-block toy model stands in for mlx-lm's Llama."""
import asyncio

import pytest

pytest.importorskip("mlx")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tuner.lora import LoRALinear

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
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.layers = [_Block(8), _Block(8)]
        self.out = nn.Linear(8, 16, bias=False)

    def __call__(self, token_ids):
        hidden = self.embed(token_ids)
        for layer in self.layers:
            hidden = hidden + layer.self_attn.q_proj(hidden)
            hidden = hidden + layer.mlp.up_proj(hidden)
        return self.out(hidden)


def _open():
    mx.random.seed(0)
    backend = MlxBackend()
    spec = lora_spec({"rank": 4, "alpha": 8, "train_unembed": False})
    handle = backend.open_model("m", _Tiny(), spec, "tiny", 32)
    return backend, handle


def test_rank_zero_and_the_unembedding_are_refused():
    with pytest.raises(BackendError, match="full fine-tuning"):
        lora_spec({"rank": 0, "train_unembed": False})
    with pytest.raises(BackendError, match="unembedding"):
        lora_spec({"rank": 4, "alpha": 4})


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


def test_an_adapter_round_trips(tmp_path):
    backend, handle = _open()
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]

    async def run():
        await backend.forward_backward(handle, data, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=0.2))
        await backend.save_checkpoint(handle, tmp_path, step=1)
        fresh = backend.open_model("n", _Tiny(), handle.spec, "tiny", 32)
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
