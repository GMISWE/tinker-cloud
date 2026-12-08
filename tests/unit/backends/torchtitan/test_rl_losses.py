import math

import pytest
import torch

from tinkercloud.training.backends.torchtitan.losses import cispo, importance_sampling, ppo


def _lp(logits, targets):
    return torch.log_softmax(logits.detach().float(), dim=-1).gather(
        -1, targets.long().unsqueeze(-1)).squeeze(-1)


def test_importance_sampling_of_a_matching_sample_is_minus_the_advantage():
    logits = torch.zeros(1, 1, 3, requires_grad=True)
    targets = torch.zeros(1, 1, dtype=torch.long)
    out = importance_sampling(logits, targets, torch.full((1, 1), -math.log(3)), torch.full((1, 1), 2.0))
    assert out.loss.item() == pytest.approx(-2.0, abs=1e-5)
    out.loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_a_zero_advantage_with_an_infinite_sampling_logprob_is_zero():
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    targets = torch.zeros(1, 2, dtype=torch.long)
    out = importance_sampling(
        logits, targets,
        torch.tensor([[float("-inf"), -math.log(3)]]),
        torch.tensor([[0.0, 2.0]]),
    )
    assert math.isclose(out.loss.item(), -2.0, abs_tol=1e-5)
    out.loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0


def test_ppo_uses_the_clip_when_the_ratio_is_past_it():
    logits = torch.zeros(1, 1, 3)
    targets = torch.zeros(1, 1, dtype=torch.long)
    lp = _lp(logits, targets)
    out = ppo(logits, targets, lp - 3, torch.ones(1, 1), clip_low=0.8, clip_high=1.2)
    assert math.isclose(out.loss.item(), -1.2, abs_tol=1e-5)
    plain = importance_sampling(logits, targets, lp - 3, torch.ones(1, 1))
    assert plain.loss.item() < -20


def test_an_extreme_ratio_stays_finite():
    logits = torch.zeros(1, 1, 3, requires_grad=True)
    targets = torch.zeros(1, 1, dtype=torch.long)
    out = importance_sampling(logits, targets, torch.full((1, 1), float("-inf")), torch.ones(1, 1))
    assert math.isfinite(out.loss.item())
    assert math.isclose(out.loss.item(), -math.exp(20), rel_tol=1e-5)
    out.loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad) == 0


def test_cispo_matches_the_detached_ratio_and_gives_it_no_gradient():
    logits = torch.tensor([[[0.0, 1.0, 0.0]]], requires_grad=True)
    targets = torch.zeros(1, 1, dtype=torch.long)
    sampling = torch.tensor([[-0.5]], requires_grad=True)
    advantages = torch.tensor([[1.5]])
    out = cispo(logits, targets, sampling, advantages)
    lp = _lp(logits, targets)
    ratio = torch.exp(lp - sampling.detach())
    want = -(ratio.clamp(0.0, 4.0) * lp * 1.5)
    assert math.isclose(out.loss.item(), want.item(), rel_tol=1e-5)
    out.loss.backward()
    assert sampling.grad is None or sampling.grad.item() == 0
    assert logits.grad.abs().sum() > 0
