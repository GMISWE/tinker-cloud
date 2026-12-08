"""Extreme values on a live verl server with 4 GPUs, through the SDK and this tree's own server: a
sampling logprob whose ratio is beyond float32, a gradient norm that is not finite, and a loss that is
not finite. Before the guards the first gave a NaN loss and NaN gradients, the second was reported as a
step taken, and the third as a pass done.

The client queues the optimizer step behind the pass without waiting, so a failed pass leaves its
gradients in place and the step behind it fails on its norm: the weights stay where they were.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_verl_extreme_values.py -s
"""
import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("verl")
import torch

if torch.cuda.device_count() < 4:
    pytest.skip("needs 4 GPUs", allow_module_level=True)

from tinker import types

from .conftest import unload
from .live_datums import N, PROMPT, sdk_ce_datum, token_rows
from .verl_smollm3 import NUM_GPUS, STUDENT

EXTREME = -1e30   # a finite sampling logprob whose ratio overflows float32
ROWS = token_rows(4)
CE = [sdk_ce_datum(types, tokens) for tokens in ROWS]
SMALL_STEP = types.AdamParams(learning_rate=1e-9)   # a step the checks after it do not depend on


@pytest.fixture(scope="module")
def client(live_sdk):
    service = live_sdk("verl", NUM_GPUS=str(NUM_GPUS))
    client = service.create_lora_training_client(base_model=STUDENT, rank=0).result()
    yield client
    unload(live_sdk.servers[-1], client.model_id)


def _logprob_sum(client) -> float:
    """The sum of the batch's logprobs under the model's weights as they are."""
    outputs = client.forward(CE, "cross_entropy").result().loss_fn_outputs
    return sum(sum(output["logprobs"].data) for output in outputs)


def _weighted(scale: float) -> list:
    """The cross-entropy batch with every weight times `scale`."""
    return [types.Datum(model_input=datum.model_input, loss_fn_inputs={
        "target_tokens": datum.loss_fn_inputs["target_tokens"],
        "weights": types.TensorData(data=[w * scale for w in datum.loss_fn_inputs["weights"].data],
                                    dtype="float32", shape=[N])}) for datum in CE]


def _next_step_succeeds(client, tag: str) -> None:
    client.forward_backward(CE, "cross_entropy").result()
    step = client.optim_step(SMALL_STEP).result()
    print(f"[{tag}] the next step: {step}")
    assert math.isfinite(step.metrics["grad_norm"])


def test_extreme_sampling_logprobs_are_clamped_and_counted(client):
    """Row i has i + 1 response positions with advantage -1 and an extreme sampling logprob, 10 in all.
    Every other position has advantage 0, and half of those the same extreme logprob: a loss that
    clamps them without selecting them out counts more than 10."""
    batch, clamped = [], 0
    for i, tokens in enumerate(ROWS):
        advantages = [0.0] * N
        for position in range(PROMPT, PROMPT + i + 1):
            advantages[position] = -1.0
        clamped += i + 1
        sampling = [EXTREME if position % 2 == 0 or advantages[position] else -1.0 for position in range(N)]
        batch.append(types.Datum(
            model_input=types.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[N]),
                "logprobs": types.TensorData(data=sampling, dtype="float32", shape=[N]),
                "advantages": types.TensorData(data=advantages, dtype="float32", shape=[N])}))
    assert clamped == 10
    for loss_fn in ("importance_sampling", "ppo", "cispo"):
        metrics = dict(client.forward_backward(batch, loss_fn).result().metrics)
        print(f"\n[extreme] {loss_fn}: loss:sum {metrics['loss:sum']!r} "
              f"clamped_positions:sum {metrics['clamped_positions:sum']!r}")
        assert math.isfinite(metrics["loss:sum"])
        assert metrics["clamped_positions:sum"] == clamped
        if loss_fn != "cispo":
            assert metrics["loss:sum"] == pytest.approx(clamped * math.exp(20.0), rel=1e-3)
    step = client.optim_step(SMALL_STEP).result()
    print(f"[extreme] the step after the clamped passes: {step}")
    assert math.isfinite(step.metrics["grad_norm"])


def test_a_step_with_a_non_finite_gradient_norm_fails_and_the_weights_stay(client):
    """Weights of 1e30 leave the loss finite in float64 and the gradient norm infinite."""
    before = _logprob_sum(client)
    metrics = dict(client.forward_backward(_weighted(1e30), "cross_entropy").result().metrics)
    print(f"\n[norm] forward_backward loss:sum {metrics['loss:sum']!r}")
    assert math.isfinite(metrics["loss:sum"])
    with pytest.raises(ValueError, match="grad norm is inf.*not taken") as refused:
        client.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    after = _logprob_sum(client)
    print(f"[norm] optim_step raised: {refused.value}")
    print(f"[norm] logprob sum before {before:.6f} after {after:.6f}")
    assert after == pytest.approx(before, rel=1e-6)
    _next_step_succeeds(client, "norm")


def test_a_pass_with_a_non_finite_loss_fails_and_so_does_the_step_behind_it(client):
    """A pass that zeroed its gradients when its loss came out infinite would let the step behind it
    succeed on zero gradients: the step must fail on its norm."""
    before = _logprob_sum(client)
    with pytest.raises(ValueError, match="loss:sum.*not finite") as refused_pass:
        client.forward_backward(_weighted(3e38), "cross_entropy").result()
    with pytest.raises(ValueError, match="grad norm is nan") as refused_step:
        client.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    after = _logprob_sum(client)
    print(f"\n[loss] forward_backward raised: {refused_pass.value}")
    print(f"[loss] optim_step raised: {refused_step.value}")
    print(f"[loss] logprob sum before {before:.6f} after {after:.6f}")
    assert after == pytest.approx(before, rel=1e-6)
    _next_step_succeeds(client, "loss")
