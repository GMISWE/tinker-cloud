"""What the MLX backend owes the wire: sampling stops, prompt logprob positions, dropout, the step's norm, and the
guards on values that are not finite. Each case names the defect that passes every other case."""
import asyncio
import math
import re
import threading

import pytest

pytest.importorskip("mlx")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from training.backends.base import BackendError, SampleRequestError
from training.backends.mlx import backend as mlx_backend
from training.backends.mlx.backend import MlxBackend
from training.backends.mlx.lora import lora_spec
from training.models.requests import AdamParams, Datum

from .test_train import _Tiny, _Tok, _datum, _open


def _logprobs(model, tokens):
    logits = model(mx.array(tokens)[None])[0]
    return np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))


def _greedy(handle, prompt):
    handle.model.eval()
    return int(np.argmax(_logprobs(handle.model, prompt)[-1]))


def _sample(backend, handle, prompt, n=1, **params):
    return asyncio.run(backend.sample(handle, "r", prompt, n, {"max_tokens": 4, "temperature": 0, **params}))


def test_a_default_sample_stops_at_eos_and_an_empty_stop_list_does_not():
    # the defect: `stop` unread, so a default sample never stops at EOS and runs to max_tokens
    backend, handle = _open()
    handle.tokenizer.eos_token_ids = {_greedy(handle, [1, 2])}
    stopped = _sample(backend, handle, [1, 2])["sequences"][0]
    assert stopped["stop_reason"] == "stop" and len(stopped["tokens"]) == 1
    free = _sample(backend, handle, [1, 2], stop=[])["sequences"][0]
    assert free["stop_reason"] == "length" and len(free["tokens"]) == 4


def test_an_empty_stop_list_still_stops_at_stop_token_ids():
    # the defect: stop=[] dropping stop_token_ids with EOS, as SGLang's ignore_eos does; vLLM keeps them.
    # The stop id is the EOS token too, so only stop_token_ids can end the sequence.
    backend, handle = _open()
    first = _greedy(handle, [1, 2])
    handle.tokenizer.eos_token_ids = {first}
    sequence = _sample(backend, handle, [1, 2], stop=[], stop_token_ids=[first])["sequences"][0]
    assert sequence["stop_reason"] == "stop" and sequence["tokens"] == [first]


def test_a_stop_string_ends_the_sequence_at_the_token_that_completes_it():
    # the defect: stop strings unread; only stop_token_ids ended a sequence
    backend, handle = _open()
    first = _greedy(handle, [1, 2])
    sequence = _sample(backend, handle, [1, 2], stop=[_Tok().decode([first])])["sequences"][0]
    assert sequence["stop_reason"] == "stop" and sequence["tokens"] == [first]


def test_a_stop_string_does_not_turn_eos_off():
    # the defect: EOS added only when `stop` is absent, so a renderer's stop strings run past EOS
    backend, handle = _open()
    handle.tokenizer.eos_token_ids = {_greedy(handle, [1, 2])}
    sequence = _sample(backend, handle, [1, 2], stop=["no such text"])["sequences"][0]
    assert sequence["stop_reason"] == "stop" and len(sequence["tokens"]) == 1


@pytest.mark.parametrize("top_k", [-1, 0, 16, 50, 200000])
def test_a_top_k_outside_the_vocabulary_filters_nothing(top_k):
    # the defect: mlx-lm's top-k raises unless 0 < k < vocabulary; the server's default 50 is above a toy's 16
    backend, handle = _open()
    sequence = _sample(backend, handle, [1, 2], temperature=1.0, top_k=top_k, top_p=0.9, stop=[])["sequences"][0]
    assert len(sequence["tokens"]) == 4


def test_a_cancelled_sample_stops_generating():
    # the defect: the thread runs every token of a sample nobody awaits, ahead of every other model's work
    backend, handle = _open()
    calls = []
    real = mlx_backend._draw

    def counting(*args):
        calls.append(1)
        return real(*args)

    async def run():
        task = asyncio.ensure_future(backend.sample(handle, "r", [1, 2], 1, {"max_tokens": 30, "temperature": 0, "stop": []}))
        while not calls:
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await backend._run(lambda: None)   # the thread is past the sample
        return len(calls)

    mlx_backend._draw = counting
    try:
        drawn = asyncio.run(run())
    finally:
        mlx_backend._draw = real
    assert drawn < 30


def test_deleting_a_model_stops_its_running_sample():
    # the defect: the delete waits behind every token of the model's own sample, and so does every other model
    backend, handle = _open()
    calls = []
    real = mlx_backend._draw

    def counting(*args):
        calls.append(1)
        return real(*args)

    async def run():
        task = asyncio.ensure_future(backend.sample(handle, "r", [1, 2], 1, {"max_tokens": 30, "temperature": 0, "stop": []}))
        while not calls:
            await asyncio.sleep(0.001)
        await backend.delete_model(handle)
        with pytest.raises(BackendError, match="was deleted during sample"):
            await task
        return len(calls)

    mlx_backend._draw = counting
    try:
        drawn = asyncio.run(run())
    finally:
        mlx_backend._draw = real
    assert drawn < 30


def test_a_cancelled_forward_backward_leaves_no_gradients():
    # the defect: the thread finishes the pass nobody awaits and adds its gradients to the next step
    backend, handle = _open()
    started, proceed = threading.Event(), threading.Event()
    real = mlx_backend._batch_loss

    def held_back(*args):
        started.set()
        proceed.wait(10)
        return real(*args)

    async def run():
        task = asyncio.ensure_future(backend.forward_backward(handle, [_datum([1, 2], [1, 2], [1, 1])], "cross_entropy"))
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        proceed.set()
        await backend._run(lambda: None)   # the thread is past the pass

    mlx_backend._batch_loss = held_back
    try:
        asyncio.run(run())
    finally:
        mlx_backend._batch_loss = real
    assert handle.accum is None and handle.passes == 0


def test_an_empty_stop_string_is_refused():
    # the defect: "" is in every text, so each sample ends after one token with no error
    backend, handle = _open()
    with pytest.raises(SampleRequestError, match="empty stop string"):
        _sample(backend, handle, [1, 2], stop=[""])


def test_top_k_filters_before_top_p():
    # the defect: top-p first keeps two tokens of [0.35, 0.3, 0.2, 0.15] and top-k 2 changes nothing; vLLM
    # keeps two by top-k, and the nucleus of 0.5 over those two is the first alone
    mx.random.seed(0)
    logprobs = mx.log(mx.array([0.35, 0.3, 0.2, 0.15]))
    drawn = {mlx_backend._draw(logprobs, {"temperature": 1.0, "top_k": 2, "top_p": 0.5}) for _ in range(50)}
    assert drawn == {0}


def test_a_small_temperature_on_float16_logprobs_draws_the_most_likely_token():
    # Catches a division in float16: 1e-8 rounds to 0 there, the scaled values are -inf or NaN, and the draw is the
    # last id (the 4-bit Qwen2.5-0.5B drew padding id 151935 at every step at temperature 1e-5).
    mx.random.seed(0)
    logprobs = mx.log(mx.array([0.35, 0.3, 0.2, 0.15])).astype(mx.float16)
    drawn = {mlx_backend._draw(logprobs, {"temperature": 1e-8}) for _ in range(20)}
    assert drawn == {0}


def test_a_temperature_below_float32s_smallest_normal_draws_the_most_likely_token():
    # Catches a temperature below float32's smallest normal being divided by: Metal flushes 1e-38 to 0, the most
    # likely token's 0 / 0 is NaN, and the draw is the last id.
    mx.random.seed(0)
    logprobs = mx.log(mx.array([0.35, 0.3, 0.2, 0.15]))
    drawn = {mlx_backend._draw(logprobs, {"temperature": 1e-38}) for _ in range(20)}
    assert drawn == {0}


def test_a_flat_distribution_near_float32s_smallest_normal_draws_the_most_likely_token():
    # Catches a division without the shift: at 1.2e-38 every unshifted log-probability of 100 near-equal tokens
    # passes float32's range, logsumexp of all -inf is NaN, and the draw is the last id.
    mx.random.seed(0)
    probs = mx.array([0.012] + [0.988 / 99] * 99)
    logprobs = mx.log(probs)
    drawn = {mlx_backend._draw(logprobs, {"temperature": 1.2e-38}) for _ in range(20)}
    assert drawn == {0}


def test_top_k_one_draws_the_most_likely_token_at_any_temperature():
    # the defect: top_k unread, so temperature 2 draws from the full distribution
    backend, handle = _open()
    first = _greedy(handle, [1, 2])
    sampled = _sample(backend, handle, [1, 2], n=8, temperature=2.0, top_k=1, max_tokens=1, stop=[])
    assert [s["tokens"] for s in sampled["sequences"]] == [[first]] * 8


def test_a_sampled_logprob_is_the_models_at_temperature_one():
    # the defect: a logprob taken after temperature or top-k, which the trainer's ratio cannot use
    backend, handle = _open()
    sampled = _sample(backend, handle, [1, 2], temperature=2.0, top_k=3, max_tokens=1, stop=[], seed=0)
    token, logprob = sampled["sequences"][0]["tokens"][0], sampled["sequences"][0]["logprobs"][0]
    assert logprob == pytest.approx(float(_logprobs(handle.model, [1, 2])[-1][token]), abs=1e-5)


def test_prompt_logprob_i_scores_token_i_given_the_tokens_before_it():
    # the defect: logits[i], which predict token i + 1, scored against token i
    backend, handle = _open()
    prompt = [1, 2, 3, 4]
    got = asyncio.run(backend.sample(handle, "r", prompt, 1, {"max_tokens": 1, "temperature": 0}, prompt_logprobs=True))
    reference = _logprobs(handle.model, prompt)
    assert got["prompt_logprobs"][0] is None
    assert got["prompt_logprobs"][1:] == pytest.approx([float(reference[i - 1][prompt[i]]) for i in (1, 2, 3)], abs=1e-5)


@pytest.mark.parametrize("tokens, targets, error", [
    # catches a check of the targets alone: MLX reads an embedding row past the end as zeros
    ([1, 2, 16], [1, 2, 3], "model_input holds token id 16, outside the model's vocabulary of 16"),
    # catches a check of the input alone: a logit past the end is read as 0, a log-probability never given
    ([1, 2, 3], [1, 2, 16], "target_tokens holds token id 16, outside the model's vocabulary of 16"),
    # catches a bound on the upper end only (a negative id counts from the end and scores the last token), and
    # a bound checked after int(), which reads -0.5 as token 0
    ([1, 2, 3], [1, 2, -0.5], "target_tokens holds token id -0.5, outside the model's vocabulary of 16"),
    # catches a missing integer check: int() reads 15.9 as token 15, and the pass trains on it
    ([1, 2, 3], [1, 2, 15.9], "target_tokens holds token id 15.9, which is not an integer"),
    # catches a check that takes a bool for a number: int(True) is token 1
    ([1, 2, 3], [1, 2, True], "target_tokens holds token id True, which is not an integer"),
    # catches a check that refuses bools alone: "2" <= 16 then raises TypeError, not a refusal
    ([1, 2, 3], [1, 2, "2"], "target_tokens holds token id '2', which is not an integer"),
])
def test_a_token_id_outside_the_vocabulary_is_refused(tokens, targets, error):
    backend, handle = _open()
    datum = _datum(tokens, targets, weights=[1.0] * 3)
    for op in ("forward_backward", "forward"):
        with pytest.raises(BackendError) as refused:
            asyncio.run(getattr(backend, op)(handle, [datum], "cross_entropy"))
        assert str(refused.value) == f"[mlx] {op}: {error}" and handle.accum is None
    with pytest.raises(BackendError) as refused:
        asyncio.run(backend.get_logprobs(handle, [datum]))
    assert str(refused.value) == f"[mlx] get_logprobs: {error}"


def test_a_handle_needs_its_vocabulary():
    # the defect: a handle built without one refuses every id as "outside the model's vocabulary of 0"
    with pytest.raises(TypeError, match=re.escape(
            "MlxHandle.__init__() missing 1 required keyword-only argument: 'vocabulary'")):
        mlx_backend.MlxHandle(model_id="m", backend_type="mlx")


@pytest.mark.parametrize("datum, loss_fn, error", [
    # catches _batch_loss naming forward_backward for a loss input it refuses
    (_datum([1, 2, 3], [1, 2, 3], weights=[1.0, 1.0]), "cross_entropy", "weights has length 2 and the input has length 3"),
    # catches _pass naming forward_backward for a loss it does not serve
    (_datum([1, 2, 3], [1, 2, 3], weights=[1.0] * 3), "dpo", "loss 'dpo' is not served"),
    # catches _tokens naming forward_backward for an image input
    (Datum.model_validate({"model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]},
                                                       {"type": "image", "data": "aGk=", "format": "png"}]},
                           "loss_fn_inputs": {"target_tokens": {"data": [1, 2], "dtype": "int64", "shape": [2]}}}),
     "cross_entropy", "mlx does not train image inputs"),
])
def test_a_refused_forward_names_forward(datum, loss_fn, error):
    backend, handle = _open()
    with pytest.raises(BackendError) as refused:
        asyncio.run(backend.forward(handle, [datum], loss_fn))
    assert str(refused.value) == f"[mlx] forward: {error}"


def test_a_prompt_token_outside_the_vocabulary_is_refused():
    # the defect: the prompt's id 16 embeds as zeros and the sample runs on that
    backend, handle = _open()
    with pytest.raises(SampleRequestError) as refused:
        _sample(backend, handle, [1, 16])
    assert str(refused.value) == "[mlx] sample: the prompt holds token id 16, outside the model's vocabulary of 16"


def test_get_logprobs_without_targets_is_refused():
    # the defect: the input's own tokens scored one position late, with no error
    backend, handle = _open()
    datum = _datum([1, 2, 3], [1, 2, 3])
    del datum.loss_fn_inputs["target_tokens"]
    with pytest.raises(BackendError, match="target_tokens"):
        asyncio.run(backend.get_logprobs(handle, [datum]))


def test_two_forwards_of_one_datum_agree_under_lora_dropout():
    # the defect: LoRA modules left in training mode, so dropout stays on outside forward_backward
    mx.random.seed(0)
    backend = MlxBackend()
    handle = backend.open_model("m", _Tiny(), _Tok(), lora_spec({"rank": 4, "dropout": 0.5, "train_unembed": False}), "tiny", 32)
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]

    async def run():
        await backend.forward_backward(handle, data, "cross_entropy")
        await backend.apply_optimizer_step(handle, AdamParams(learning_rate=0.5))   # lora_b leaves zero: dropout now matters
        return [(await backend.forward(handle, data, "cross_entropy"))["loss"] for _ in range(4)]

    losses = asyncio.run(run())
    assert len(set(losses)) == 1


def test_the_step_reports_the_norm_before_the_clip():
    # the defect: min(norm, clip) returned, so a client watching for an explosion sees the clip value
    data = [_datum([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1])]

    async def norm(clip):
        backend, handle = _open()
        await backend.forward_backward(handle, data, "cross_entropy")
        return (await backend.apply_optimizer_step(handle, AdamParams(grad_clip_norm=clip)))["grad_norm"]

    unclipped = asyncio.run(norm(0.0))
    assert unclipped > 1e-3
    assert asyncio.run(norm(unclipped / 10)) == pytest.approx(unclipped, rel=1e-5)


def test_a_step_on_a_norm_that_is_not_finite_is_refused_and_the_model_trains_on():
    # the defect: a NaN norm scales the clip by 1, the update writes NaN and the version advances
    backend, handle = _open()
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1])]

    async def run():
        await backend.forward_backward(handle, data, "cross_entropy")
        handle.accum = tree_map(lambda g: g * float("nan"), handle.accum)
        mx.eval(handle.accum)
        before = [np.array(v) for _k, v in tree_flatten(handle.model.trainable_parameters())]
        with pytest.raises(BackendError, match="not taken"):
            await backend.apply_optimizer_step(handle, AdamParams(grad_clip_norm=1.0))
        after = [np.array(v) for _k, v in tree_flatten(handle.model.trainable_parameters())]
        await backend.forward_backward(handle, data, "cross_entropy")
        result = await backend.apply_optimizer_step(handle, AdamParams())
        return before, after, result

    before, after, result = asyncio.run(run())
    assert all(np.array_equal(b, a) for b, a in zip(before, after))
    assert handle.weight_version == 1 and math.isfinite(result["grad_norm"])


def test_a_pass_whose_loss_is_not_finite_leaves_no_gradients():
    # the defect: inf gradients stored before the result is refused, then applied by the queued step
    backend, handle = _open()
    result = asyncio.run(backend.forward_backward(
        handle, [_datum([1, 2, 3, 4], [1, 2, 3, 4], [float("inf"), 1, 1, 1])], "cross_entropy"))
    assert not math.isfinite(result["loss"])
    assert handle.accum is None and handle.passes == 0


def test_an_extreme_sampling_logprob_is_clamped_and_counted_and_an_inactive_one_is_selected_out():
    # the defect: exp(logp - q) with q = -inf gives an infinite loss; with A = 0 it gives inf * 0
    backend, handle = _open()
    q = [-0.1, float("-inf"), float("-inf"), -0.2]
    data = [_datum([1, 2, 3, 4], [1, 2, 3, 4], logprobs=q, advantages=[1.0, 1.0, 0.0, -1.0])]
    for loss_fn in ("importance_sampling", "ppo"):
        result = asyncio.run(backend.forward_backward(handle, data, loss_fn))
        assert math.isfinite(result["loss"])
        assert result["metrics"]["clamped_positions:sum"] == 1
    assert math.isfinite(asyncio.run(backend.apply_optimizer_step(handle, AdamParams()))["grad_norm"])


def test_a_zero_weight_selects_out_a_target_the_model_gives_no_mass():
    # the defect: 0 * (-inf) is NaN in the cross-entropy sum
    backend, handle = _open()

    class NoMassOnTokenZero(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __call__(self, token_ids):
            return self.inner(token_ids) + mx.array([float("-inf")] + [0.0] * 15)

    handle.model = NoMassOnTokenZero(handle.model)
    result = asyncio.run(backend.forward(handle, [_datum([1, 2, 3], [0, 2, 3], [0, 1, 1])], "cross_entropy"))
    assert math.isfinite(result["loss"])


def test_a_pass_runs_off_the_event_loop_thread():
    # the defect: MLX work inside the coroutine, which holds the engine's loop for a whole pass
    backend, handle = _open()
    seen = []
    real = mlx_backend._batch_loss

    def recording(*args):
        seen.append(threading.current_thread().name)
        return real(*args)

    mlx_backend._batch_loss = recording
    try:
        asyncio.run(backend.forward(handle, [_datum([1, 2], [1, 2], [1, 1])], "cross_entropy"))
    finally:
        mlx_backend._batch_loss = real
    assert seen and all(name.startswith("mlx") for name in seen)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_logprobs_of_a_half_precision_model_are_taken_in_float32(dtype):
    # the defect: a log-softmax in the model's own bfloat16, whose values from 16 to 32 are 0.125 apart: a token
    # of probability 0.95 scored 0.0. The trainer, the sampler and the prompt scores each take one.
    class HalfPrecision(_Tiny):
        def __call__(self, token_ids):
            return (20 + 3 * super().__call__(token_ids)).astype(dtype)

    backend = MlxBackend()
    mx.random.seed(0)
    handle = backend.open_model("m", HalfPrecision(), _Tok(), lora_spec({"rank": 4, "train_unembed": False}), "tiny", 32)
    tokens, targets = [1, 2, 3], [2, 3, 4]
    exact = np.array(handle.model(mx.array(tokens)[None])[0].astype(mx.float32)).astype(np.float64)
    exact -= np.log(np.exp(exact - exact.max(-1, keepdims=True)).sum(-1, keepdims=True)) + exact.max(-1, keepdims=True)
    expected = pytest.approx([exact[i][t] for i, t in enumerate(targets)], abs=1e-4)

    trained = asyncio.run(backend.forward(handle, [_datum(tokens, targets, weights=[1.0] * 3)], "cross_entropy"))
    assert trained["loss_fn_outputs"][0]["logprobs"]["data"] == expected
    scored = asyncio.run(backend.sample(
        handle, "r", [1, 2, 3, 4], 1, {"max_tokens": 1, "temperature": 0}, prompt_logprobs=True))
    assert scored["prompt_logprobs"][1:] == expected
    sampled = _sample(backend, handle, tokens, temperature=0, max_tokens=1, stop=[])["sequences"][0]
    assert sampled["logprobs"] == pytest.approx([exact[-1][sampled["tokens"][0]]], abs=1e-4)
