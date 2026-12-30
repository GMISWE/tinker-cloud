"""The nemo_rl backend with `NEMORL_SAMPLER=megatron` and a logprob chunk size, through the tinker SDK and this
tree's own server, on Qwen2.5-0.5B with a LoRA: the trainer scores a row in chunks, and a sampled logprob still has
its bits.

Needs 2 GPUs, nemo_rl, and the model in the HF cache; starts its own Ray instance and its own servers.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_megatron_sampler_chunk.py -s -v
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs 2 GPUs", allow_module_level=True)

from .conftest import unload
from .megatron_sampler_checks import SERVER, check_a_long_prompt, check_same_bits_after_each_sync

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.mark.parametrize("chunk_size", [16, 256])
def test_a_logprob_chunk_size_keeps_the_trainers_bits(live_sdk, chunk_size):
    """Catches a chunked logprob whose bits depend on where a chunk ends: the trainer scores sampled rows of 69 to
    146 tokens, which 16 cuts and 256 does not, and a prompt of 9000, which both cut."""
    service = live_sdk("nemo_rl", **SERVER, NEMORL_MEGATRON_LOGPROB_CHUNK_SIZE=str(chunk_size))
    client = service.create_lora_training_client(base_model=MODEL, rank=8)
    try:
        sampler = check_same_bits_after_each_sync(client)
        check_a_long_prompt(client, sampler, 9000)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
