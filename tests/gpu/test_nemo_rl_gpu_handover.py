"""The log line of each GPU handover through the tinker SDK and this tree's own server, with vLLM on the trainer's GPUs:
every rank reads its own GPU, and vLLM holds the share it was given.

Needs 2 GPUs that no other process uses (the CPU suites open one on GPU 0), nemo_rl, and the model in the HF cache; starts its own Ray instance and its own
servers.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_gpu_handover.py -s -v
"""
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import torch

from .conftest import unload
from .megatron_sampler_checks import ask, ce_datum, random_tokens

if torch.cuda.device_count() < 2:
    pytest.skip("needs 2 GPUs", allow_module_level=True)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SHARE = 0.3


def gpu_gib() -> float:
    """The first GPU's memory, read through the driver: a CUDA context of this process would be one more on the GPU."""
    import pynvml
    pynvml.nvmlInit()
    try:
        return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).total / 2**30
    finally:
        pynvml.nvmlShutdown()


def handovers(server) -> list[dict]:
    lines = server.log_path.read_text().splitlines()
    return [json.loads(line.partition("GPU handover ")[2]) for line in lines if "GPU handover {" in line]


@pytest.mark.parametrize("megatron", ["0", "1"])
def test_each_handover_logs_every_ranks_own_gpu(live_sdk, megatron):
    """Catches a reading of PyTorch's current GPU: a Megatron worker answers it in another thread, where that is GPU 0
    for every rank. Catches a vLLM share that never reaches the engine too."""
    import tinker

    service = live_sdk("nemo_rl", NUM_GPUS="2", NEMORL_MEGATRON=megatron,
                       NEMORL_VLLM_GPU_MEMORY_UTILIZATION=str(SHARE))
    server = live_sdk.servers[-1]
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    rows = [ce_datum(random_tokens(seed, 64)) for seed in range(4)]
    try:
        for _ in range(2):
            passed = client.forward_backward(rows, "cross_entropy")
            stepped = client.optim_step(tinker.AdamParams(learning_rate=1e-5))
            passed.result(), stepped.result()
        sampler = client.save_weights_and_get_sampling_client()
        client.forward(rows, "cross_entropy").result()
        assert ask(sampler, random_tokens(9, 8), max_tokens=8).result().sequences[0].tokens
    finally:
        unload(server, client.model_id)

    lines = handovers(server)
    for line in lines:
        print(f"[handover] {json.dumps(line)}", flush=True)
    assert [(line["to"], line["operation"], line["weight_version"]) for line in lines] == [
        ("trainer", "forward_backward", 0), ("engine", "apply_optimizer_step", 1),
        ("trainer", "forward_backward", 1), ("engine", "apply_optimizer_step", 2),
        ("trainer", "forward", 2), ("engine", "sample", 2)]
    share = SHARE * gpu_gib()
    for line in lines:
        assert line["model_id"] == client.model_id and len(line["ranks_gib"]) == 2
        for rank in line["ranks_gib"]:
            assert rank["allocated"] > 0, "the rank read a GPU that is not its own"
            assert len(rank["processes"]) == 2, "a GPU holds one trainer and one vLLM"
            if line["to"] == "engine":
                assert abs(rank["processes"][0] - share) < 1
