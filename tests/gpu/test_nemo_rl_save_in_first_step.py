"""A checkpoint saved inside a nemo_rl model's first optimizer step, before any update, loads with its optimizer
state on the DTensor worker. The save finds gradients and no optimizer state, which no later save does.

Needs 2 GPUs and the model in the HF cache; starts its own Ray instance and its own server.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_save_in_first_step.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl")

from .conftest import unload
from .live_datums import sdk_ce_datum, token_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def test_a_save_in_the_first_step_loads_with_its_optimizer_state(live_sdk):
    """Regression guarded: the save reported success and the load with optimizer state failed."""
    import tinker
    from tinker import types

    service = live_sdk("nemo_rl", NUM_GPUS="2")
    adam = tinker.AdamParams(learning_rate=1e-4)
    batch = [sdk_ce_datum(types, t) for t in token_rows(4)]

    def train(client):
        client.forward_backward(batch, "cross_entropy").result()

    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        train(client)   # the step is open, no update was made
        saved = client.save_state("in-first-step").result().path
        first = client.optim_step(adam).result().metrics["grad_norm"]
    finally:
        unload(live_sdk.servers[-1], client.model_id)
    # a model that has trained takes no load
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        client.load_state_with_optimizer(saved).result()
        train(client)
        again = client.optim_step(adam).result().metrics["grad_norm"]
        print(f"\n[save] grad_norm of the first step {first}, of the same step after the load {again}")
        assert again == pytest.approx(first, rel=1e-3)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
