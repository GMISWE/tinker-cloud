"""The nemo_rl backend with `NEMORL_SAMPLER=megatron` through the tinker SDK and this tree's own server, on
Qwen3.5-9B with a LoRA: a vision-language checkpoint with Gated DeltaNet layers, served as its language model. A
sampled logprob has the trainer's bits, also for a prompt longer than one engine step, and an image is refused.

Needs 4 GPUs of 80 GB, nemo_rl, and Qwen/Qwen3.5-9B in the HF cache; starts its own Ray instance and its own server.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_megatron_sampler_qwen35.py -s -v
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import torch

if torch.cuda.device_count() < 4:
    pytest.skip("needs 4 GPUs", allow_module_level=True)

from .conftest import unload
from .megatron_sampler_checks import SERVER, as_input, check_a_long_prompt, check_same_bits_after_each_sync, random_tokens

MODEL = "Qwen/Qwen3.5-9B"
LONG_PROMPT_TOKENS = 9000   # the engine takes 8192 tokens in one step
# The settings Qwen3.5-9B fits four 80 GB GPUs with: recompute and chunked logprobs for the trainer, 4 GiB of KV
# cache a GPU beside the weights.
QWEN35 = {**SERVER, "NUM_GPUS": "4", "NEMORL_MEGATRON_KV_CACHE_GB": "4", "NEMORL_MEGATRON_RECOMPUTE": "1",
          "NEMORL_MEGATRON_LOGPROB_CHUNK_SIZE": "256", "NEMORL_MAX_SEQ_LEN": "12288"}


def image_chunk():
    from tinker import types
    return types.ImageChunk(data=b"not decoded: the request is refused first", format="png", expected_tokens=4)


def check_a_sampled_image_is_refused(sampler):
    """Catches an image prompt whose image is dropped and whose text is sampled alone."""
    from tinker import types
    prompt = types.ModelInput(chunks=[*as_input(random_tokens(8, 9)).chunks, image_chunk()])
    with pytest.raises(Exception, match="sampling is served text-only") as refused:
        sampler.sample(prompt=prompt, num_samples=1, sampling_params=types.SamplingParams(max_tokens=4)).result()
    print(f"[refused] {refused.value}", flush=True)
    assert "400" in str(refused.value)


def check_an_image_is_refused(client):
    """Catches an image dropped on the way to a model built without its vision tower."""
    from tinker import types
    tokens = random_tokens(7, 9)
    image = image_chunk()
    datum = types.Datum(
        model_input=types.ModelInput(chunks=[*as_input(tokens[:-1]).chunks, image]),
        loss_fn_inputs={"target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[8]),
                        "weights": types.TensorData(data=[1.0] * 8, dtype="float32", shape=[8])})
    for call in (client.forward, client.forward_backward):
        with pytest.raises(Exception, match="served text-only") as refused:
            call([datum], "cross_entropy").result()
        print(f"[refused] {refused.value}", flush=True)
        assert "400" in str(refused.value)


def test_qwen35_samples_with_the_trainers_bits(live_sdk):
    """Catches a Gated DeltaNet layer that serves another function than it trains, and a chunked prefill that
    loses the layer's state between two steps or scores the prompt on the wrong positions."""
    service = live_sdk("nemo_rl", **QWEN35)
    client = service.create_lora_training_client(base_model=MODEL, rank=8)
    try:
        check_an_image_is_refused(client)
        sampler = check_same_bits_after_each_sync(client)
        check_a_long_prompt(client, sampler, LONG_PROMPT_TOKENS)
        check_a_sampled_image_is_refused(sampler)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
