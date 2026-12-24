"""The nemo_rl backend with `NEMORL_SAMPLER=megatron` through the tinker SDK and this tree's own server, on a
model with experts, which the engine samples from its own copy of the weights: a sampled logprob has the
trainer's bits, and a cancelled sample frees the GPUs. The test writes the model, a small Qwen3-MoE of random weights.

Needs 2 GPUs, nemo_rl, and the Qwen2.5-0.5B-Instruct tokenizer in the HF cache; starts its own Ray instance and
its own server.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_megatron_sampler_moe.py -s -v
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs 2 GPUs", allow_module_level=True)

from .conftest import unload
from .megatron_sampler_checks import (
    SERVER, check_a_cancelled_sample_frees_the_gpus, check_a_sample_inside_a_step,
    check_long_prompts_and_a_full_kv_cache, check_same_bits_after_each_sync)

LAYERS, HEADS, HEAD_WIDTH = 4, 8, 128
KV_BYTES_PER_TOKEN = LAYERS * 2 * HEADS * HEAD_WIDTH * 2   # key and value; 2 bytes of a bf16


@pytest.fixture(scope="module")
def moe_path(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
    path = tmp_path_factory.mktemp("qwen3-moe")
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size=151936, hidden_size=512, intermediate_size=1024, moe_intermediate_size=512, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, num_key_value_heads=HEADS, head_dim=HEAD_WIDTH, num_experts=16,
        num_experts_per_tok=4, decoder_sparse_step=1, norm_topk_prob=True, max_position_embeddings=32768,
        bos_token_id=151643, eos_token_id=151645))
    model.to(torch.bfloat16).save_pretrained(path)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").save_pretrained(path)
    return str(path)


def test_a_model_with_experts_samples_with_the_trainers_bits(live_sdk, moe_path):
    service = live_sdk("nemo_rl", **SERVER)
    client = service.create_lora_training_client(base_model=moe_path, rank=8)
    try:
        check_same_bits_after_each_sync(client)
        sampler = check_a_sample_inside_a_step(client)
        check_a_cancelled_sample_frees_the_gpus(client, sampler, live_sdk.servers[-1].base_url)
        check_long_prompts_and_a_full_kv_cache(client, sampler, prompt_tokens=5000, num_requests=64, new_tokens=3000,
                                               kv_bytes_per_token=KV_BYTES_PER_TOKEN)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
