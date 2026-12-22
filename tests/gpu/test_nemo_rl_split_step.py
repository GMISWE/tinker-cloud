"""A nemo_rl optimizer step on NeMo RL's split train API, through the SDK and this tree's own server, on each
worker: each forward_backward returns its datums' logprobs in datum order, a step of two calls on the same
datums has twice the gradient norm of a step of one, a clipped loss reports its range and the step no loss of
its own, a colocated sample sent inside a step returns before the step closes and the step keeps its
gradients, a step whose weights sum below zero trains, and the Megatron worker refuses a LoRA seed below 1
by name.

Needs 2 GPUs and the model in the HF cache; starts its own Ray instance and its own server per worker.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_split_step.py -s
"""
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl")
import torch

from .conftest import unload
from .live_datums import MASK, sdk_ce_datum, sdk_rl_datum, token_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WORKER_ENV = {"dtensor": {}, "megatron": {"NEMORL_MEGATRON": "1"}}
LENGTHS = (37, 64, 21, 50, 50)   # unsorted, two equal: dynamic batching reorders them
# the limits of (b) and (e), set after the first reading
NORM_REL = 1e-3
SAMPLE_BOUND_S = 120.0


def _datum(types, g, length):
    tokens = torch.randint(100, 20000, (length + 1,), generator=g).tolist()
    return types.Datum(model_input=types.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs={
        "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[length]),
        "weights": types.TensorData(data=[1.0] * length, dtype="float32", shape=[length])})


def _logprobs(result):
    return [torch.tensor(o["logprobs"].data) for o in result.loss_fn_outputs]


@pytest.mark.parametrize("worker", ["dtensor", "megatron"])
def test_a_step_on_the_split_train_api(live_sdk, worker):
    import tinker
    from tinker import types

    service = live_sdk("nemo_rl", NUM_GPUS="2", **WORKER_ENV[worker])
    if worker == "megatron":
        # (d) Megatron-Bridge's RNG setup asserts a seed above 0; the create is refused before any worker
        with pytest.raises((tinker.BadRequestError, ValueError), match=r"400.*seed 0") as refused:
            service.create_lora_training_client(base_model=MODEL, rank=8, seed=0).get_info()
        print(f"\n[split] {worker} (d) seed 0: {str(refused.value)[:200]}")
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    adam = tinker.AdamParams(learning_rate=1e-12)
    try:
        # (a) each datum's forward_backward logprobs are its own
        g = torch.Generator().manual_seed(0)
        data = [_datum(types, g, n) for n in LENGTHS]
        ref = _logprobs(client.forward(data, "cross_entropy").result())
        trained = client.forward_backward(data, "cross_entropy")
        client.optim_step(adam).result()
        got = _logprobs(trained.result())
        assert [len(t) for t in got] == list(LENGTHS)
        for i, (a, b) in enumerate(zip(got, ref)):
            gap = (a - b).abs()
            others = [(a - other).abs().mean().item() for j, other in enumerate(ref) if j != i and len(other) == len(a)]
            print(f"[split] {worker} (a) datum {i}: max gap {gap.max():.4f}, mean {gap.mean():.5f}, "
                  f"same-length others {others}")
            assert gap.max() < 0.05
            assert all(o > 10 * gap.mean().item() for o in others)

        # (b) a step of two calls on the same datums sums both calls' gradients
        batch = [sdk_ce_datum(types, t) for t in token_rows(4)]

        def norm(calls):
            sent = [client.forward_backward(batch, "cross_entropy") for _ in range(calls)]
            result = client.optim_step(adam).result()
            for call in sent:
                call.result()
            return result.metrics["grad_norm"]
        one, two = norm(1), norm(2)
        print(f"[split] {worker} (b) grad_norm one call {one}, two calls {two}, ratio {two / one:.6f}")
        assert two == pytest.approx(2 * one, rel=NORM_REL)

        # (c) the clip range comes with the call; the step reports no loss of its own
        rl = [sdk_rl_datum(types, t, [-m for m in MASK]) for t in token_rows(4)]
        ppo = client.forward_backward(rl, "ppo")
        closed = client.optim_step(adam).result()
        metrics = dict(ppo.result().metrics)
        print(f"[split] {worker} (c) ppo call metrics {metrics}; optim_step metrics {dict(closed.metrics)}")
        assert (metrics["clip_low_threshold:unique"], metrics["clip_high_threshold:unique"]) == pytest.approx((0.8, 1.2))
        assert "total_loss" not in closed.metrics

        # (e) a sample inside the step returns before the step closes, and the step keeps the gradients of
        # the call before it: the norm is that of (b)'s two calls
        sampler = client.save_weights_and_get_sampling_client()
        prompt = types.ModelInput.from_ints(token_rows(1)[0][:8])
        params = types.SamplingParams(max_tokens=4, temperature=0.0)
        sampler.sample(prompt, 1, params).result()   # the engine serves before the step
        client.forward_backward(batch, "cross_entropy").result()   # the step is open
        sent = time.monotonic()
        sampler.sample(prompt, 1, params).result(timeout=SAMPLE_BOUND_S)
        waited = time.monotonic() - sent
        client.forward_backward(batch, "cross_entropy").result()
        around = client.optim_step(adam).result().metrics["grad_norm"]
        print(f"[split] {worker} (e) sample inside the step returned after {waited:.1f} s; grad_norm of the two "
              f"calls around it {around}, without it {two}, ratio {around / two:.6f}")
        assert waited < SAMPLE_BOUND_S and around == pytest.approx(two, rel=NORM_REL)

        # (f) weights that sum below zero train: the same datums with every weight negated give the
        # negated gradient, so the norm of (b)'s one call (a custom loss sends signed weights)
        negated = [types.Datum(model_input=datum.model_input, loss_fn_inputs={
            "target_tokens": datum.loss_fn_inputs["target_tokens"],
            "weights": types.TensorData(data=[-m for m in MASK], dtype="float32", shape=[len(MASK)]),
        }) for datum in batch]
        sent = client.forward_backward(negated, "cross_entropy")
        signed = client.optim_step(adam).result().metrics["grad_norm"]
        sent.result()
        print(f"[split] {worker} (f) grad_norm with every weight negated {signed}, positive {one}, "
              f"ratio {signed / one:.6f}")
        assert signed == pytest.approx(one, rel=NORM_REL)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
