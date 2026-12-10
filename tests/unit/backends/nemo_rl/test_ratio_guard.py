"""TinkerSumPGLoss's guard on the importance ratio: where a masked-in position with a nonzero advantage
has a log-ratio beyond the clamp, its ratio is e^20 and the loss counts it; every other position reaches
the parent loss with the sampling logprob it came with."""
import importlib.util
import math

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("nemo_rl") is None:
    pytest.skip("torch / nemo_rl not installed", allow_module_level=True)

import torch

if not torch.cuda.is_available():
    pytest.skip("ClippedPGLossFn gathers on CUDA", allow_module_level=True)

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

from tinkercloud.training.backends.common.importance_ratio import CLAMPED_POSITIONS
from tinkercloud.training.backends.nemo_rl.loss_config import TINKER_PG_LOSS_DEFAULTS
from tinkercloud.training.backends.nemo_rl.losses import TinkerSumPGLoss
from tinkercloud.training.core.loss_registry import clip_thresholds

DEV = "cuda"
RL_LOSS_FNS = ("importance_sampling", "ppo", "cispo")
# a finite sampling logprob whose ratio overflows float32, and what a sampler returns for a token whose
# logprob was not finite
EXTREME = [-1e30, -math.inf]
LOGPROB = -0.5   # the model's logprob at every position


def _config(loss_fn: str) -> dict:
    """The ClippedPGLossConfig fields the backend's step builds for `loss_fn` at Tinker's default clip range."""
    if loss_fn == "importance_sampling":
        return dict(TINKER_PG_LOSS_DEFAULTS)
    low, high = clip_thresholds(loss_fn, None)
    return {**TINKER_PG_LOSS_DEFAULTS, "ratio_clip_min": 1.0 - low, "ratio_clip_max": high - 1.0,
            "use_cispo": loss_fn == "cispo"}


def _batch(sampling_logprobs: list, advantages: list, mask: list):
    """One row whose first position is the prompt token (no loss); the lists give the positions after it.
    Returns (the model's logprobs [1, n] as a leaf, the batch)."""
    n = len(advantages)
    row = lambda values: torch.tensor([[0.0, *values]], device=DEV)   # noqa: E731
    curr = torch.full((1, n), LOGPROB, device=DEV, requires_grad=True)
    return curr, BatchedDataDict({
        "input_ids": torch.zeros(1, n + 1, dtype=torch.long, device=DEV),
        "advantages": row(advantages), "prev_logprobs": row(sampling_logprobs),
        "generation_logprobs": row(sampling_logprobs),
        "reference_policy_logprobs": torch.zeros(1, n + 1, device=DEV),
        "token_mask": row(mask), "sample_mask": torch.ones(1, device=DEV)})


def _loss(loss_fn: str, sampling_logprobs: list, advantages: list, mask=None):
    """(loss, gradient on the model's logprobs [n], the loss's own count)."""
    curr, batch = _batch(sampling_logprobs, advantages, mask or [1.0] * len(advantages))
    loss, metrics = TinkerSumPGLoss(_config(loss_fn))(curr, batch, torch.tensor(1.0, device=DEV),
                                                      torch.tensor(float(len(advantages)), device=DEV))
    loss.backward()
    return loss.item(), curr.grad[0], metrics[CLAMPED_POSITIONS]


@pytest.mark.parametrize("extreme", EXTREME)
@pytest.mark.parametrize("loss_fn", RL_LOSS_FNS)
def test_a_position_beyond_the_clamp_is_counted_once(loss_fn, extreme):
    """Regression guarded: the clamp ran and its count was dropped (`ratio, _ = importance_ratio(...)`),
    so a step whose loss the clamp changed reported nothing. The second position has the same logprob and
    advantage 0, the third the same logprob outside the mask: a count over every position reports 3."""
    loss, grad, clamped = _loss(loss_fn, [extreme, extreme, extreme, LOGPROB], [-1.0, 0.0, -1.0, 0.0],
                                mask=[1.0, 1.0, 0.0, 1.0])
    assert clamped == 1
    assert isinstance(clamped, int)   # the workers' results cross Ray: a tensor there pins its device
    assert math.isfinite(loss) and torch.isfinite(grad).all()
    if loss_fn != "cispo":
        # -A * ratio with A = -1: the ratio is e^20 (485165184.0 on verl's twin, read 2026-12-08)
        assert loss == pytest.approx(math.exp(20.0), rel=1e-5)


@pytest.mark.parametrize("extreme", EXTREME)
@pytest.mark.parametrize("loss_fn", RL_LOSS_FNS)
def test_a_zero_advantage_position_is_not_counted(loss_fn, extreme):
    """Regression guarded: a clamp with no selection counts the position, and the count then reports a
    deviation the loss does not have (e^20 * 0 is 0)."""
    loss, grad, clamped = _loss(loss_fn, [extreme, LOGPROB], [0.0, 1.0])
    assert clamped == 0
    assert math.isfinite(loss) and torch.isfinite(grad).all()


@pytest.mark.parametrize("loss_fn", ["importance_sampling", "ppo"])
def test_the_gradient_goes_through_the_ratio_inside_the_clamp_only(loss_fn):
    """Regression guarded: a guard that rewrites every sampling logprob as `curr - log(ratio)` with a
    detached ratio keeps the loss and loses the gradient at every position. The ratio inside the clamp is
    e^0.1, within ppo's default clip range, so both losses are -A * ratio there."""
    advantage, inside = 0.7, LOGPROB - 0.1
    _, grad, clamped = _loss(loss_fn, [-1e30, inside], [advantage, advantage])
    assert clamped == 1
    assert grad[0].item() == 0.0   # the clamped ratio is a constant
    assert grad[1].item() == pytest.approx(-advantage * math.exp(LOGPROB - inside), rel=1e-6)


def test_cispo_weights_the_logprob_by_the_clipped_ratio_at_a_clamped_position():
    """cispo is -A * sg(clip(ratio)) * logp: the ratio carries no gradient anywhere, so the clamp changes
    the weight only. Regression guarded: a clamped position dropped from cispo (weight 0), or weighted by
    e^20 because the clip ran before the clamp's ratio reached it."""
    advantage, inside = 0.7, LOGPROB - 0.1
    _, high = clip_thresholds("cispo", None)
    _, grad, clamped = _loss("cispo", [-1e30, inside], [advantage, advantage])
    print(f"cispo gradient: clamped position {grad[0].item()}, inside {grad[1].item()}, clip high {high}")
    assert clamped == 1
    assert grad[0].item() == pytest.approx(-advantage * high, rel=1e-6)
    assert grad[1].item() == pytest.approx(-advantage * math.exp(LOGPROB - inside), rel=1e-6)


@pytest.mark.parametrize("loss_fn", RL_LOSS_FNS)
def test_a_batch_inside_the_clamp_is_the_parent_loss_exactly(loss_fn):
    """Regression guarded: a guard that takes every sampling logprob through exp and log moves an
    ordinary batch's loss by a rounding error per position. The parent is ClippedPGLossFn with both
    normalisation factors 1."""
    generator = torch.Generator().manual_seed(0)
    n = 32
    sampling = (LOGPROB + 3.0 * torch.randn(n, generator=generator)).tolist()
    advantages = torch.randn(n, generator=generator).tolist()
    one = torch.tensor(1.0, device=DEV)
    curr, batch = _batch(sampling, advantages, [1.0] * n)
    ours, metrics = TinkerSumPGLoss(_config(loss_fn))(curr, batch, torch.tensor(5.0, device=DEV),
                                                      torch.tensor(float(n), device=DEV))
    parent, _ = ClippedPGLossFn(ClippedPGLossConfig(**_config(loss_fn)))(
        next_token_logprobs=curr, data=batch, global_valid_seqs=one, global_valid_toks=one)
    assert metrics[CLAMPED_POSITIONS] == 0
    assert ours.item() == parent.item()
