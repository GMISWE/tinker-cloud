"""What a nemo_rl optimizer step reports, through the SDK and this tree's own server: `total_loss` is
the sum of the loss over the step's datums at any number of training GPUs and on either worker, and a
clipped loss reports its clip range.

With the sampler logprobs equal to the model's own, importance_sampling is minus the sum of the
advantages. cross_entropy is minus the weighted sum of the logprobs the step returns.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_reported_metrics.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl")

from .conftest import unload
from .live_datums import MASK, PROMPT, RESPONSE, sdk_ce_datum, sdk_rl_datum, token_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROWS = 8
WORKER_ENV = {"dtensor": {}, "megatron": {"NEMORL_MEGATRON": "1"}}


def step(client, batch, loss_fn, config=None):
    import tinker
    buffered = client.forward_backward(batch, loss_fn, loss_fn_config=config)
    result = client.optim_step(tinker.AdamParams(learning_rate=1e-12)).result()
    buffered.result()   # a refused forward_backward fails here, not as a step over an empty buffer
    return result


@pytest.mark.parametrize("worker", ["dtensor", "megatron"])
@pytest.mark.parametrize("gpus", ["2", "4"])
def test_total_loss_is_the_sum_over_the_datums(live_sdk, gpus, worker):
    """The step divided the worker's loss by the number of training GPUs: 2 GPUs reported half the sum
    and 4 a quarter, for every loss."""
    from tinker import types
    data = token_rows(ROWS)

    service = live_sdk("nemo_rl", NUM_GPUS=gpus, **WORKER_ENV[worker])
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        # the first step returns the model's logprobs; at this learning rate the second step's are the same
        first = step(client, [sdk_rl_datum(types, t, [-m for m in MASK]) for t in data], "importance_sampling")
        own = [list(o["logprobs"].data[-RESPONSE:]) for o in first.loss_fn_outputs]
        matched = [sdk_rl_datum(types, t, [0.0] * PROMPT + lp) for t, lp in zip(data, own, strict=True)]
        reported = step(client, matched, "importance_sampling").metrics["total_loss"]
        print(f"\n[reported] {worker} gpus={gpus} importance_sampling: sum {-float(ROWS * RESPONSE)}, total_loss {reported}")
        assert reported == pytest.approx(-float(ROWS * RESPONSE), rel=1e-4)
    finally:
        unload(live_sdk.servers[-1], client.model_id)

    # a model's loss is fixed at its first forward_backward, so cross_entropy takes its own
    service = live_sdk("nemo_rl", NUM_GPUS=gpus, **WORKER_ENV[worker])
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        result = step(client, [sdk_ce_datum(types, t) for t in data], "cross_entropy")
        expected = -sum(float(sum(o["logprobs"].data[-RESPONSE:])) for o in result.loss_fn_outputs)
        print(f"[reported] {worker} gpus={gpus} cross_entropy: sum {expected}, total_loss {result.metrics['total_loss']}")
        assert result.metrics["total_loss"] == pytest.approx(expected, rel=1e-4)
    finally:
        unload(live_sdk.servers[-1], client.model_id)


def test_a_ppo_step_reports_its_clip_range(live_sdk):
    """The step reported the range under keys with no reduction, which no other backend used."""
    from tinker import types

    service = live_sdk("nemo_rl", NUM_GPUS="2")
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        batch = [sdk_rl_datum(types, t, [-m for m in MASK]) for t in token_rows(ROWS)]
        metrics = dict(step(client, batch, "ppo", {"clip_low_threshold": 0.9, "clip_high_threshold": 1.3}).metrics)
        print(f"\n[reported] ppo step metrics {metrics}")
        assert (metrics["clip_low_threshold:unique"], metrics["clip_high_threshold:unique"]) == pytest.approx((0.9, 1.3))
        assert "clip_low_threshold" not in metrics and "clip_high_threshold" not in metrics
    finally:
        unload(live_sdk.servers[-1], client.model_id)
