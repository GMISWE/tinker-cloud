"""A PEFT load of the adapter this backend exports gives the MLX model's logits, on a model whose embedding is
also its unembedding. MLX applies the embedding's LoRA factors on the output side too; PEFT does only when the
exported config says `ensure_weight_tying`.

Needs Apple silicon with mlx and mlx-lm, and peft on the path. Both sides run in float32: mlx-lm loads this
model's weights as bfloat16, and at that precision the two frameworks differ by more than the adapter's effect.
"""
import asyncio
import json

import pytest

pytest.importorskip("mlx", reason="needs Apple silicon with mlx")
pytest.importorskip("peft", reason="needs peft beside the environment")

import mlx.core as mx
import numpy as np
import peft
import torch
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear
from transformers import AutoModelForCausalLM

from training.backends.mlx.backend import MlxBackend

MODEL = "HuggingFaceTB/SmolLM2-135M"   # tie_word_embeddings; 135M parameters
TEXT = "The capital of France is Paris, and the capital of Italy is Rome. Both are old cities."


def _mlx_logits(model, tokens):
    model.eval()
    logits = model(mx.array(tokens)[None])[0]
    mx.eval(logits)
    return np.array(logits)


def _torch_logits(model, tokens):
    with torch.no_grad():
        return model(torch.tensor([tokens])).logits[0].numpy()


def test_peft_gives_the_mlx_logits_for_an_adapter_on_a_tied_embedding(tmp_path):
    backend = MlxBackend()

    async def export():
        handle = await backend.create_model("m", "r", MODEL, 0, {"rank": 8, "alpha": 16}, optimizer="adamw")
        tokens = handle.tokenizer.encode(TEXT)

        def move_the_factors():
            # B starts at zero, where every adapter is the base model: give each a random value instead
            handle.model.set_dtype(mx.float32)
            for _path, module in handle.model.named_modules():
                if isinstance(module, (LoRALinear, LoRAEmbedding)):
                    module.lora_b = 0.02 * mx.random.normal(module.lora_b.shape)
            mx.eval(handle.model.parameters())
            return _mlx_logits(handle.model, tokens)

        logits = await backend._run(move_the_factors)
        assert isinstance(handle.model.model.embed_tokens, LoRAEmbedding)
        await backend.save_checkpoint(handle, tmp_path, step=1)
        return tokens, logits

    tokens, mlx_logits = asyncio.run(export())
    adapter = tmp_path / "hf_adapter"
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    base_logits = _torch_logits(base, tokens)
    with_adapter = _torch_logits(peft.PeftModel.from_pretrained(base, str(adapter)).eval(), tokens)

    config = json.loads((adapter / "adapter_config.json").read_text())
    del config["ensure_weight_tying"]
    untied = tmp_path / "untied"
    untied.mkdir()
    (untied / "adapter_config.json").write_text(json.dumps(config))
    (untied / "adapter_model.safetensors").write_bytes((adapter / "adapter_model.safetensors").read_bytes())
    input_side_only = _torch_logits(
        peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
                                       str(untied)).eval(), tokens)

    effect = float(np.abs(mlx_logits - base_logits).max())
    exported = float(np.abs(mlx_logits - with_adapter).max())
    without_switch = float(np.abs(mlx_logits - input_side_only).max())
    print(f"\n[parity] adapter's effect on the logits {effect:.4g}; max |mlx - peft| as exported {exported:.4g}, "
          f"without ensure_weight_tying {without_switch:.4g}; peft {peft.__version__}")
    assert effect > 1.0, "the adapter barely moves the logits: the comparison shows nothing"
    assert exported < 1e-3 * effect
    assert without_switch > 10 * exported, "the switch no longer matters: the test does not reach the tied path"
