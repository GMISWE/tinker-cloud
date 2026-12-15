"""One case per layer type the MLX LoRA code meets: a quantized linear, a tied embedding, a mixture-of-experts
layer, and what create_model reads from the model's config.json."""
import asyncio
import json
import math

import pytest

pytest.importorskip("mlx")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, QuantizedSwitchLinear, SwitchLinear
from safetensors.numpy import load_file

from training.backends.base import BackendError
from training.backends.mlx import backend as mlx_backend
from training.backends.mlx.backend import MlxBackend
from training.backends.mlx.lora import lora_spec
from training.models.requests import AdamParams

from .test_train import _Block, _Tiny, _Tok, _datum, _factors, _open_seeded

DATA = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]


class _Body(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, dim)
        self.layers = [_Block(dim)]


class _Tied(nn.Module):
    """mlx-lm's shape for a model without lm_head: the blocks on `.model`, logits through the embedding."""
    def __init__(self, dim=8):
        super().__init__()
        self.model = _Body(dim)

    def __call__(self, token_ids):
        hidden = self.model.embed_tokens(token_ids)
        for layer in self.model.layers:
            hidden = hidden + layer.self_attn.q_proj(hidden) + layer.mlp.up_proj(hidden)
        return self.model.embed_tokens.as_linear(hidden)


def _train_and_save(model, tmp_path, **lora):
    mx.random.seed(0)
    backend = MlxBackend()
    handle = backend.open_model("m", model, _Tok(), lora_spec({"rank": 4, "alpha": 8, **lora}), "tiny", 32)

    async def run():
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=0.2))
        await backend.save_checkpoint(handle, tmp_path, step=1)

    asyncio.run(run())
    return backend, handle, load_file(tmp_path / "hf_adapter" / "adapter_model.safetensors")


def test_a_tied_embedding_is_exported_under_pefts_embedding_names_and_round_trips(tmp_path):
    # the defect: lora_A.weight / lora_B.weight on an embedding, which a PEFT load does not find
    backend, handle, stored = _train_and_save(_Tied(), tmp_path)
    assert isinstance(handle.model.model.embed_tokens, LoRAEmbedding)
    stem = "base_model.model.model.embed_tokens"
    assert stored[f"{stem}.lora_embedding_A"].shape == (4, 16)   # (rank, vocabulary)
    assert stored[f"{stem}.lora_embedding_B"].shape == (8, 4)    # (hidden, rank)
    assert not [key for key in stored if key.startswith(stem) and "lora_A" in key]
    assert json.loads((tmp_path / "hf_adapter" / "adapter_config.json").read_text())["ensure_weight_tying"] is True
    fresh = backend.open_model("n", _Tied(), _Tok(), handle.spec, "tiny", 32)
    asyncio.run(backend.load_checkpoint(fresh, tmp_path))
    assert np.allclose(np.array(fresh.model.model.embed_tokens.lora_b), np.array(handle.model.model.embed_tokens.lora_b))
    assert float(mx.sum(mx.abs(fresh.model.model.embed_tokens.lora_b))) > 0


def test_a_tied_embedding_of_another_rank_is_refused(tmp_path):
    # the defect: an embedding's factors are stored (rank, vocabulary) and (hidden, rank), the transpose of a
    # linear's; a shape check that skips the embedding, or compares it unflipped, loads rank 4 into rank 8
    backend, _, _ = _train_and_save(_Tied(), tmp_path)
    fresh = backend.open_model("n", _Tied(), _Tok(), lora_spec({"rank": 8, "alpha": 8}), "tiny", 32)
    with pytest.raises(BackendError) as refused:
        asyncio.run(backend.load_checkpoint(fresh, tmp_path))
    assert str(refused.value) == (
        "[mlx] load_checkpoint: base_model.model.model.embed_tokens.lora_embedding_A has shape [4, 16] in the "
        "adapter and [8, 16] in this model")


def test_a_quantized_linear_is_adapted_trained_and_exported(tmp_path):
    # the defect: a quantized layer skipped or exported with the wrong orientation; only nn.Linear was built
    model = _Tiny(dim=32)   # mlx quantizes in groups of 32 at the least
    model.layers[0].self_attn.q_proj = nn.QuantizedLinear.from_linear(model.layers[0].self_attn.q_proj, group_size=32)
    _backend, handle, stored = _train_and_save(model, tmp_path, train_unembed=False)
    assert isinstance(handle.model.layers[0].self_attn.q_proj, LoRALinear)
    assert stored["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (4, 32)
    assert stored["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].shape == (32, 4)
    assert float(np.abs(stored["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]).sum()) > 0


def test_a_quantized_tied_embedding_is_adapted_and_exported(tmp_path):
    # the defect: a 4-bit model's embedding, the common case on a Mac, skipped or exported in another shape
    model = _Tied(dim=32)
    model.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(model.model.embed_tokens, group_size=32)
    _backend, handle, stored = _train_and_save(model, tmp_path)
    assert isinstance(handle.model.model.embed_tokens, LoRAEmbedding)
    assert stored["base_model.model.model.embed_tokens.lora_embedding_A"].shape == (4, 16)
    assert float(np.abs(stored["base_model.model.model.embed_tokens.lora_embedding_B"]).sum()) > 0


def test_an_embedding_inside_a_block_is_adapted_and_exported_as_an_embedding(tmp_path):
    # the defect: a block's embedding exported under a linear's key names
    class WithEmbedding(_Tiny):
        def __init__(self):
            super().__init__()
            self.layers[0].self_attn.position = nn.Embedding(4, 8)

        def __call__(self, token_ids):
            positions = mx.arange(token_ids.shape[-1]) % 4
            return super().__call__(token_ids) + self.lm_head(self.layers[0].self_attn.position(positions))

    _backend, handle, stored = _train_and_save(WithEmbedding(), tmp_path, train_unembed=False)
    assert isinstance(handle.model.layers[0].self_attn.position, LoRAEmbedding)
    assert stored["base_model.model.layers.0.self_attn.position.lora_embedding_A"].shape == (4, 4)
    # this model has an lm_head: PEFT refuses the switch on a model with no tied weights
    assert "ensure_weight_tying" not in json.loads((tmp_path / "hf_adapter" / "adapter_config.json").read_text())
    assert float(np.abs(stored["base_model.model.layers.0.self_attn.position.lora_embedding_B"]).sum()) > 0


@pytest.mark.parametrize("experts", [lambda: SwitchLinear(8, 8, 2), lambda: QuantizedSwitchLinear(64, 8, 2)],
                         ids=["switch", "quantized_switch"])
def test_a_selected_mixture_of_experts_layer_is_refused_and_an_unselected_one_is_not(experts):
    # the defect: train_mlp=True leaves the experts untrained with no error
    def model():
        tiny = _Tiny()
        tiny.layers[0].mlp.experts = experts()
        return tiny

    with pytest.raises(BackendError, match="mixture-of-experts"):
        MlxBackend().open_model("m", model(), _Tok(), lora_spec({"rank": 4}), "tiny", 32)
    MlxBackend().open_model("m", model(), _Tok(), lora_spec({"rank": 4, "train_mlp": False}), "tiny", 32)


def _create(monkeypatch, raw):
    monkeypatch.setattr(mlx_backend, "read_raw_hf_config", lambda base_model: raw)
    monkeypatch.setattr("mlx_lm.load", lambda base_model: (_Tiny(), _Tok()))
    return asyncio.run(MlxBackend().create_model("m", "r", "org/tiny", 0, {"rank": 4}, optimizer="adamw"))


def test_the_context_length_is_the_models_own(monkeypatch):
    # the defect: 2048 for every model, so a 3000-token prompt on a 32k model is refused
    handle = _create(monkeypatch, {"architectures": ["TinyForCausalLM"], "max_position_embeddings": 32768})
    assert handle.context_length == 32768


def test_a_model_that_declares_a_classification_head_is_refused(monkeypatch):
    # the defect: a classification model accepted by a language-modeling backend
    with pytest.raises(BackendError, match="language-modeling only"):
        _create(monkeypatch, {"architectures": ["TinyForSequenceClassification"], "num_labels": 3,
                              "max_position_embeddings": 512})


def test_a_model_that_cannot_be_adapted_is_refused_by_name(monkeypatch):
    # the defect: an error raised while the loaded model is adapted leaves create_model as it was raised
    def broken(*_args):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(mlx_backend, "_adapted", broken)
    with pytest.raises(BackendError, match="could not adapt org/tiny: shape mismatch"):
        _create(monkeypatch, {"architectures": ["TinyForCausalLM"], "max_position_embeddings": 512})


def test_a_model_whose_config_cannot_be_read_is_refused_by_name(monkeypatch):
    # the defect: the hub's own exception leaves create_model, with no backend and no operation on it
    def missing(base_model):
        raise OSError("no such repository")

    monkeypatch.setattr(mlx_backend, "read_raw_hf_config", missing)
    with pytest.raises(BackendError, match="could not read the config of org/typo"):
        asyncio.run(MlxBackend().create_model("m", "r", "org/typo", 0, {"rank": 4}, optimizer="adamw"))


@pytest.mark.parametrize("model", [_Tiny, _Tied])
def test_a_lora_starts_from_its_seed(model):
    """Catches a layer type left to mlx-lm's draw from MLX's global generator (`_Tied`'s embedding is a
    LoRAEmbedding): two models of one seed start alike whatever the model id or the generator's state, and
    another seed starts apart."""
    first = _factors(_open_seeded("a", model(), 3, 1))
    same = _factors(_open_seeded("b", model(), 3, 2))
    other = _factors(_open_seeded("a", model(), 4, 1))
    assert first.keys() == same.keys() == other.keys()
    assert all(np.array_equal(first[path], same[path]) for path in first)
    assert not any(np.array_equal(first[path], other[path]) for path in first)


@pytest.mark.parametrize("model", [_Tiny, _Tied])
def test_a_seeded_factor_is_drawn_in_mlx_lms_range(model):
    """Catches a bound read from the rank axis, or a one-sided draw: each A factor is uniform in +-1/sqrt(its
    rows), as mlx-lm draws it, a linear's input width or a tied embedding's vocabulary."""
    for path, factor in _factors(_open_seeded("m", model(), 3, 0)).items():
        bound = 1 / math.sqrt(factor.shape[0])
        assert np.abs(factor).max() <= bound, (path, factor.shape)
        assert factor.max() > bound / 2 and factor.min() < -bound / 2, (path, factor.min(), factor.max())


def test_layers_of_one_shape_start_apart():
    """Catches one key reused for every layer: the two blocks' q_proj factors have one shape and must differ."""
    factors = _factors(_open_seeded("m", _Tiny(), 3, 0))
    q_projs = [factor for path, factor in factors.items() if path.endswith("self_attn.q_proj")]
    assert len(q_projs) == 2 and not np.array_equal(q_projs[0], q_projs[1])
