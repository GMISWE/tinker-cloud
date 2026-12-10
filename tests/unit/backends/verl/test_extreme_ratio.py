"""verl's RL losses on a sampling logprob whose ratio is beyond float32, through the loss the backend
installs on a batch it built. Every model logprob is LOGPROB. Before the guard a position with
advantage 0 gave inf * 0 = NaN in the loss and in every gradient of the batch, and one with a nonzero
advantage gave an infinite loss."""
import math
from functools import partial

import pytest
import torch

pytest.importorskip("verl", reason="the backend nests the batch with verl's padding helpers")

from tinkercloud.training.backends.verl import backend as verl_backend
from tinkercloud.training.backends.verl.backend import VerlBackend
from tinkercloud.training.backends.common.importance_ratio import CLAMPED_POSITIONS
from tinkercloud.training.core.loss_registry import clip_thresholds
from tinkercloud.training.models.requests import Datum

from .test_clipped_losses import LOGPROB, _loss_and_gradient, _model

RL_LOSS_FNS = ("importance_sampling", "ppo", "cispo")
# a finite sampling logprob whose ratio overflows float32, and the value a sampler returns for a token
# whose logprob was not finite
EXTREME = [-1e30, -math.inf]


def _loss(loss_fn: str, sampling_logprobs: list, advantages: list):
    """One datum's (loss, gradient per token logprob, clamped positions) under `loss_fn` at Tinker's
    default clip range."""
    n = len(advantages)
    datum = Datum.model_validate({"model_input": {"tokens": list(range(1, n + 1))}, "loss_fn_inputs": {
        "target_tokens": {"data": list(range(2, n + 2)), "shape": [n]},
        "advantages": {"data": advantages, "shape": [n]},
        "logprobs": {"data": sampling_logprobs, "shape": [n]}}})
    clip_range = clip_thresholds(loss_fn, None) if loss_fn in verl_backend._CLIPPED_LOSS_FNS else None
    td = VerlBackend()._to_tensordict(_model(), [datum], loss_fn, clip_range=clip_range)
    installed = partial(verl_backend._loss_dispatch, loss_name=loss_fn)
    reported = {}

    def recording(model_output, data):
        loss, metrics = installed(model_output=model_output, data=data)
        reported.update(metrics)
        return loss, metrics

    loss, grad = _loss_and_gradient(recording, td)
    return loss, grad, reported[CLAMPED_POSITIONS]


@pytest.mark.parametrize("extreme", EXTREME)
@pytest.mark.parametrize("loss_fn, expected", zip(RL_LOSS_FNS, (-1.0, -1.0, 0.5)))
def test_a_zero_advantage_position_adds_nothing_and_is_not_counted(loss_fn, expected, extreme):
    """A clamp with no selection gives the right loss here (e^20 * 0 is 0) and counts the position: the
    count would then report a deviation the loss does not have. No guard at all gives NaN."""
    loss, grad, clamped = _loss(loss_fn, [extreme, LOGPROB], [0.0, 1.0])
    assert loss == pytest.approx(expected)
    assert torch.isfinite(grad).all()
    assert clamped == 0


@pytest.mark.parametrize("extreme", EXTREME)
@pytest.mark.parametrize("loss_fn, expected", zip(RL_LOSS_FNS, (math.exp(20.0), math.exp(20.0), -2.0)))
def test_an_extreme_ratio_is_clamped_and_counted_once(loss_fn, expected, extreme):
    """Without the clamp the loss is inf. The second position has the same logprob and advantage 0: a
    count over every response position reports 2."""
    loss, grad, clamped = _loss(loss_fn, [extreme, extreme, LOGPROB], [-1.0, 0.0, 0.0])
    assert loss == pytest.approx(expected, rel=1e-5)
    assert torch.isfinite(grad).all()
    assert clamped == 1


@pytest.mark.parametrize("per_rank, total", [(2, 2.0), ([[1, 0], [2]], 3.0)], ids=["one number", "ragged lists"])
def test_the_count_is_summed_over_ranks_and_micro_batches(monkeypatch, per_rank, total):
    """verl hands the count back as one number per micro-batch of each rank, and ranks may run different
    numbers of micro-batches: a backend that reports only a plain number drops the count on more than
    one rank, and one that stacks the lists fails on ragged ones."""
    from verl.utils import tensordict_utils

    monkeypatch.setattr(tensordict_utils, "get", lambda out, key: {CLAMPED_POSITIONS: per_rank})
    assert verl_backend._scalar_metrics(None) == {f"{CLAMPED_POSITIONS}:sum": total}
