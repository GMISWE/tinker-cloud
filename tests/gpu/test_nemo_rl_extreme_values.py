"""Extreme values on a live nemo_rl server, through the SDK and this tree's own server: a sampling
logprob whose ratio is beyond float32, and an optimizer step whose gradient norm is not finite.

The first is clamped and counted, as on verl and automodel. The second fails by name on the DTensor
worker: the step is not taken, the weights stay, the engine samples on and the model trains on.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_extreme_values.py -s
"""
import math
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl")

from .conftest import unload
from .live_datums import N, PROMPT, sdk_ce_datum, token_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROWS = 4
WORKER_ENV = {"dtensor": {}, "megatron": {"NEMORL_MEGATRON": "1"}}
EXTREME = -1e30   # a finite sampling logprob whose ratio overflows float32


def _logprob_sum(client, batch) -> float:
    """The sum of the batch's logprobs under the model's weights as they are."""
    outputs = client.forward(batch, "cross_entropy").result().loss_fn_outputs
    return sum(sum(output["logprobs"].data) for output in outputs)


def _step(client, tinker, batch, loss_fn, learning_rate):
    buffered = client.forward_backward(batch, loss_fn)
    try:
        return client.optim_step(tinker.AdamParams(learning_rate=learning_rate)).result()
    finally:
        buffered.result()


@pytest.mark.parametrize("extreme_rows", [ROWS, 1])
def test_a_step_with_a_non_finite_gradient_norm_fails_and_the_weights_stay(live_sdk, extreme_rows):
    """Weights of 3e38 make the loss and the gradient norm non-finite: the forward_backward fails on its
    loss and the optim_step on the norm. (Weights of 1e30 no longer do: the worker's norm, summed in
    float64, read 1.8e32 on 2026-12-21 and the step was taken.) With one extreme row, one training rank
    alone holds the extreme gradients. A step before it moves
    the LoRA off its zero start and fills the optimizer's momentum: without it a step taken on gradients
    the clip scaled to zero leaves the logprobs where they were, and the check below passes on a step
    that was taken. The sample after the refusal reads the engine: one left asleep by the refused step
    does not answer (none in 300 s, read 2026-12-09), and one refit with moved weights samples other
    tokens."""
    import tinker
    from tinker import types

    scale = 3e38
    ce = [sdk_ce_datum(types, tokens) for tokens in token_rows(ROWS)]
    extreme = [types.Datum(model_input=datum.model_input, loss_fn_inputs={
        "target_tokens": datum.loss_fn_inputs["target_tokens"],
        "weights": types.TensorData(data=[w * (scale if row < extreme_rows else 1.0)
                                          for w in datum.loss_fn_inputs["weights"].data],
                                    dtype="float32", shape=[N])}) for row, datum in enumerate(ce)]
    service = live_sdk("nemo_rl", NUM_GPUS="2")
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        _step(client, tinker, ce, "cross_entropy", 1e-3)
        sampler = client.save_weights_and_get_sampling_client().result()
        greedy = dict(prompt=types.ModelInput.from_ints(token_rows(1)[0][:PROMPT]), num_samples=1,
                      sampling_params=types.SamplingParams(max_tokens=4, temperature=0.0))
        sampled_before = sampler.sample(**greedy).result().sequences[0].tokens
        before = _logprob_sum(client, ce)
        trained = client.forward_backward(extreme, "cross_entropy")
        stepped = client.optim_step(tinker.AdamParams(learning_rate=1e-3))
        with pytest.raises(ValueError, match="loss:sum.*not finite"):
            trained.result()
        with pytest.raises(ValueError, match="grad norm is (inf|nan).*not taken") as refused:
            stepped.result()
        started = time.monotonic()
        sampled_after = sampler.sample(**greedy).result(timeout=120).sequences[0].tokens
        sample_s = time.monotonic() - started
        after = _logprob_sum(client, ce)
        print(f"\n[norm] {scale} rows={extreme_rows} optim_step raised: {str(refused.value)[:260]}")
        print(f"[norm] {scale} rows={extreme_rows} logprob sum before {before:.6f} after {after:.6f}")
        print(f"[norm] {scale} rows={extreme_rows} sample before {sampled_before}, "
              f"after the refusal {sampled_after} in {sample_s:.1f} s")
        assert after == pytest.approx(before, rel=1e-6)
        assert sampled_after == sampled_before
        following = _step(client, tinker, ce, "cross_entropy", 1e-3)
        moved = _logprob_sum(client, ce)
        print(f"[norm] {scale} rows={extreme_rows} the next step: {following.metrics}; logprob sum {moved:.6f}")
        assert math.isfinite(following.metrics["grad_norm"])
        assert moved != pytest.approx(before, rel=1e-6)   # the model trains on
    finally:
        unload(live_sdk.servers[-1], client.model_id)


@pytest.mark.parametrize("worker,loss_fn", [("dtensor", "importance_sampling"), ("megatron", "importance_sampling"),
                                            ("dtensor", "ppo"), ("dtensor", "cispo")])
def test_extreme_sampling_logprobs_are_clamped_and_counted(live_sdk, worker, loss_fn):
    """Row i has i + 1 response positions with advantage -1 and an extreme sampling logprob, 10 in all.
    Every other position has advantage 0, and half of those the same extreme logprob: a loss that
    clamps them without selecting them out counts more than 10. The rows are spread over the training
    ranks, so a count that is averaged over them, or read from one, is not 10."""
    import tinker
    from tinker import types

    batch, clamped = [], 0
    for i, tokens in enumerate(token_rows(ROWS)):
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
    service = live_sdk("nemo_rl", NUM_GPUS="2", **WORKER_ENV[worker])
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    try:
        trained = client.forward_backward(batch, loss_fn)
        metrics = dict(client.optim_step(tinker.AdamParams(learning_rate=1e-12)).result().metrics)
        metrics.update(trained.result().metrics)   # the loss and the clamp count come with the forward_backward
        print(f"\n[extreme] {worker} {loss_fn}: {metrics}")
        assert metrics["clamped_positions:sum"] == clamped
        assert math.isfinite(metrics["grad_norm"]) and math.isfinite(metrics["loss:sum"])
        if loss_fn != "cispo":
            assert metrics["loss:sum"] == pytest.approx(clamped * math.exp(20.0), rel=1e-3)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
