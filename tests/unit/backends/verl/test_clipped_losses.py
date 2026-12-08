"""verl's clipped losses through the backend, as a request reaches it: the call's clip thresholds reach the
loss the workers run, Tinker's defaults when the call sends none. The workers are a stand-in that runs the
installed loss on a fixed per-token logprob, as verl's engine calls it, and records the loss and its gradient."""
import asyncio
import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("verl", reason="the backend nests the batch with verl's padding helpers")

from tinkercloud.training.backends.verl import backend as verl_backend
from tinkercloud.training.backends.verl.backend import VerlBackend, VerlHandle
from tinkercloud.training.models.requests import Datum

ENGINE = {"micro_batch_size_per_gpu": 1, "infer_micro_batch_size_per_gpu": 1, "ulysses_sequence_parallel_size": 1}
LOGPROB = -0.5   # the model's logprob of every token; the sampling logprob sets the ratio


def _loss_and_gradient(loss_fn, td):
    """`loss_fn` on a batch whose every token has logprob LOGPROB: (loss, its gradient per token logprob)."""
    offsets = td["input_ids"].offsets()
    values = torch.full((int(offsets[-1]),), LOGPROB, requires_grad=True)
    model_output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets)}
    loss, _ = loss_fn(model_output=model_output, data=td)
    (grad,) = torch.autograd.grad(loss, values)
    return loss.item(), grad


class _Workers:
    """A model's worker group: runs the loss the backend installed, records (loss, gradient) per pass."""

    def __init__(self):
        self.loss_fn = None
        self.passes = []

    def set_loss_fn(self, loss_fn):
        self.loss_fn = loss_fn

    def forward_backward(self, td):
        self.passes.append(_loss_and_gradient(self.loss_fn, td))

    def release_cached_memory(self):
        pass

    def pass_memory(self):
        return [{"gpu_allocated_peak_bytes": 1, "gpu_reserved_peak_bytes": 2, "gpu_device_used_bytes": 3}]


@pytest.fixture
def backend(monkeypatch):
    """The backend with the conversions after a worker call stubbed: the stand-in returns no output."""
    backend = VerlBackend()
    monkeypatch.setattr(backend, "_converter", SimpleNamespace(
        forward_backward_to_backend=backend.converter.forward_backward_to_backend,
        extract_logprobs=lambda logprobs, data: []))
    monkeypatch.setattr(verl_backend, "_wg_call", lambda method, td: method(td))
    monkeypatch.setattr(verl_backend, "padded_logprobs", lambda out, td: None)
    monkeypatch.setattr(verl_backend, "_scalar_metrics", lambda out: {})
    return backend


def _model() -> VerlHandle:
    return VerlHandle(model_id="m", backend_type="verl", config={"engine": ENGINE}, trainer_config=None,
                      worker_group=_Workers())


def _datum(ratio: float, advantage: float) -> Datum:
    """One sampled token whose ratio exp(logp - logp_old) is `ratio` under LOGPROB."""
    return Datum.model_validate({"model_input": {"tokens": [1]}, "loss_fn_inputs": {
        "target_tokens": {"data": [2], "shape": [1]},
        "advantages": {"data": [advantage], "shape": [1]},
        "logprobs": {"data": [LOGPROB - math.log(ratio)], "shape": [1]}}})


def _passes(backend: VerlBackend, calls) -> list:
    """(loss, gradient) of each forward_backward in `calls`, a list of (datum, loss_fn, loss_fn_config),
    all on one model."""
    handle = _model()

    async def scenario():
        for datum, loss_fn, loss_fn_config in calls:
            await backend.forward_backward(handle, [datum], loss_fn, loss_fn_config)
    asyncio.run(scenario())
    return handle.worker_group.passes


def test_ppo_clips_the_ratio_at_each_calls_threshold(backend):
    """ppo ran unclipped importance sampling: both calls trained on the ratio itself (loss -2). The second
    call also fails when a model keeps its first call's thresholds, or the pass drops the call's config."""
    passes = _passes(backend, [(_datum(2.0, 1.0), "ppo", {"clip_high_threshold": 1.2}),
                               (_datum(2.0, 1.0), "ppo", {"clip_high_threshold": 1.1})])
    assert [loss for loss, _ in passes] == [pytest.approx(-1.2), pytest.approx(-1.1)]
    for _, grad in passes:   # the clipped ratio carries no gradient
        assert torch.count_nonzero(grad) == 0


@pytest.mark.parametrize("ratio, advantage, loss", [(2.0, 1.0, -1.2), (0.5, -1.0, 0.8)], ids=["high", "low"])
def test_ppo_without_thresholds_clips_at_tinkers_defaults(backend, ratio, advantage, loss):
    """A ppo call that sends no loss_fn_config is clipped at 0.8 and 1.2, both sides; it was not clipped."""
    ((got, grad),) = _passes(backend, [(_datum(ratio, advantage), "ppo", None)])
    assert got == pytest.approx(loss)
    assert torch.count_nonzero(grad) == 0


def test_ppo_keeps_the_gradient_of_a_ratio_inside_the_range(backend):
    """A ppo that detaches the ratio, or clips every ratio to a bound, passes the clipped cases above."""
    ((loss, grad),) = _passes(backend, [(_datum(1.1, 1.0), "ppo", None)])
    assert loss == pytest.approx(-1.1)
    assert grad.sum().item() == pytest.approx(-1.1)


def test_ppo_takes_the_unclipped_term_when_it_is_the_smaller(backend):
    """A ppo that only clamps the ratio, without the min, gives 1.2 here and passes every other case."""
    ((loss, grad),) = _passes(backend, [(_datum(2.0, -1.0), "ppo", None)])
    assert loss == pytest.approx(2.0)
    assert grad.sum().item() == pytest.approx(2.0)


def test_cispo_clips_the_ratio_at_each_calls_threshold(backend):
    """A cispo pass that drops the call's config clips both calls at Tinker's default upper bound, 4."""
    passes = _passes(backend, [(_datum(8.0, 1.0), "cispo", {"clip_high_threshold": 4.0}),
                               (_datum(8.0, 1.0), "cispo", {"clip_high_threshold": 2.0})])
    assert [loss for loss, _ in passes] == [pytest.approx(-4.0 * LOGPROB), pytest.approx(-2.0 * LOGPROB)]


def test_importance_sampling_is_not_clipped(backend):
    """importance_sampling keeps the whole ratio: a clip applied to every RL loss would pass the ppo tests."""
    ((loss, grad),) = _passes(backend, [(_datum(2.0, 1.0), "importance_sampling", None)])
    assert loss == pytest.approx(-2.0)
    assert grad.sum().item() == pytest.approx(-2.0)


@pytest.mark.parametrize("loss_fn", ["ppo", "cispo"])
def test_a_clipped_loss_refuses_a_batch_without_a_clip_range(loss_fn):
    """A clipped loss that fell back to a default range would train at thresholds the result does not report."""
    td = VerlBackend()._to_tensordict(_model(), [_datum(2.0, 1.0)], "ppo", clip_range=None)
    with pytest.raises(KeyError, match="clip_range"):
        _loss_and_gradient(partial(verl_backend._loss_dispatch, loss_name=loss_fn), td)
