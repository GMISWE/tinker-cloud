"""The nemo_rl backend with `NEMORL_SAMPLER=megatron` on a model whose output layer is tied to the embedding
(Qwen2.5-0.5B), through the tinker SDK and this tree's own server: a LoRA on the unembedding alone trains and
reaches the engine.

Needs 2 GPUs, nemo_rl, and the model in the HF cache; starts its own Ray instance and its own server.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_tied_unembedding.py -s -v
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs 2 GPUs", allow_module_level=True)

from .conftest import unload
from .megatron_sampler_checks import SERVER, check_same_bits_after_each_sync

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.mark.parametrize("tensor_parallel", ["1", "2"])
def test_a_lora_on_a_tied_unembedding_alone_trains_and_reaches_the_engine(live_sdk, tensor_parallel):
    """Catches a tied output layer left without the adapter the client asked for (the only trainable weights
    here, so each step must move the logprobs) and an adapter the engine does not get (its logprobs then differ
    from the trainer's). At a tensor parallel size of 2 the output layer and its adapter are split over two ranks."""
    client = live_sdk("nemo_rl", **SERVER, NEMORL_DEFAULT_TP=tensor_parallel).create_lora_training_client(
        base_model=MODEL, rank=8, train_attn=False, train_mlp=False, train_unembed=True).result()
    try:
        check_same_bits_after_each_sync(client)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
