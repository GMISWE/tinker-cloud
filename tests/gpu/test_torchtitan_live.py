"""The TorchTitan backend through the tinker SDK and this tree's own server (Qwen3-0.6B-Base, full
weights, 2 ranks): what a create refuses, a pass with fewer data than ranks, pipelined
forward_backward calls and a step, and a save resumed in a new model.

Needs 2 GPUs, the TorchTitan env and the model in the HF cache; starts its own Ray instance and its
own server.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_torchtitan_live.py -s -v
"""
import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("torchtitan", reason="needs the TorchTitan training env")
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs >= 2 GPUs", allow_module_level=True)

from .conftest import unload

MODEL = "Qwen/Qwen3-0.6B-Base"
SERVER = dict(TORCHTITAN_TRAIN_GPUS="2", TORCHTITAN_PASS_TOKENS="4096")
LENGTHS = (40, 64, 12, 150, 30)


def rank_actors():
    import ray
    return [a["name"] for a in ray.util.list_named_actors(all_namespaces=True) if a["name"].startswith("tt-")]


def test_supervised_training_and_resume_through_the_sdk(live_sdk):
    import tinker

    def datum(tokens):
        return tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={"target_tokens": tinker.TensorData(data=tokens[1:], dtype="int64", shape=[len(tokens) - 1]),
                            "weights": tinker.TensorData(data=[1.0] * (len(tokens) - 1), dtype="float32", shape=[len(tokens) - 1])})

    def loss_of(client):
        return client.forward(data, "cross_entropy").result().metrics["loss:sum"]

    # The server and its ranks must run on the pod's own packages. pod_pytest.sh's SDK_PYTHONPATH puts
    # a scratch target in front of them, which would hide a package the image lacks.
    assert os.environ["PYTHONPATH"].count(os.pathsep) == 0, "run without SDK_PYTHONPATH: " + os.environ["PYTHONPATH"]
    service = live_sdk("torchtitan", NUM_GPUS=str(torch.cuda.device_count()), **SERVER)
    server = live_sdk.servers[-1]

    # catches rank 8 silently trained as full weights
    # the SDK raises its own BadRequestError, or a ValueError holding it once its retries are spent
    with pytest.raises((tinker.BadRequestError, ValueError), match=r"400.*LoRA is not served"):
        service.create_lora_training_client(base_model=MODEL, rank=8).get_info()   # the create's result is read at the first call
    assert rank_actors() == []

    client = service.create_lora_training_client(base_model=MODEL, rank=0)
    assert client.get_info().is_lora is False
    assert len(rank_actors()) == 2

    generator = torch.Generator().manual_seed(54)
    data = [datum(torch.randint(1000, 5000, (n + 1,), generator=generator).tolist()) for n in LENGTHS]

    # fewer data than ranks: one rank's microbatch is all padding
    alone = client.forward(data[:1], "cross_entropy").result()
    assert len(alone.loss_fn_outputs) == 1 and len(alone.loss_fn_outputs[0]["logprobs"].data) == LENGTHS[0]

    before = loss_of(client)
    # sent before any result is read, as a training loop sends them
    first = client.forward_backward(data[:2], "cross_entropy")
    second = client.forward_backward(data[2:], "cross_entropy")
    step = client.optim_step(tinker.AdamParams(learning_rate=1e-4))
    first, second, step = first.result(), second.result(), step.result()
    for result, lengths in ((first, LENGTHS[:2]), (second, LENGTHS[2:])):
        assert math.isfinite(result.metrics["loss:sum"])
        assert [len(o["logprobs"].data) for o in result.loss_fn_outputs] == list(lengths)
    grad_norm = step.metrics["grad_norm"]
    assert math.isfinite(grad_norm) and grad_norm > 0
    after = loss_of(client)
    print(f"\nREAD loss before the step {before:.6f}, split over the two calls "
          f"{first.metrics['loss:sum'] + second.metrics['loss:sum']:.6f}, after {after:.6f}; grad_norm {grad_norm:.4f}")
    assert after < before

    saved = client.save_state("after-one-step").result().path
    unload(server, client.model_id)
    assert rank_actors() == [], "the unloaded model's ranks are still alive"

    resumed = service.create_training_client_from_state(saved)
    again = loss_of(resumed)
    print(f"READ loss of the saved model {after:.6f}, of the model resumed from it {again:.6f}")
    assert again == pytest.approx(after, rel=1e-5)
    resumed.forward_backward(data, "cross_entropy").result()
    assert resumed.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().metrics["grad_norm"] > 0
    unload(server, resumed.model_id)
    assert rank_actors() == []
