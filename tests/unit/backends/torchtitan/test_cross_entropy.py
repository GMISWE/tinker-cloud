import math

import pytest
import torch

from tinkercloud.training.backends.torchtitan.losses import cross_entropy


def test_one_uniform_token_is_log_three():
    logits = torch.zeros(1, 1, 3)
    out = cross_entropy(logits, torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1))
    assert math.isclose(float(out.loss), math.log(3), rel_tol=1e-6)
    assert math.isclose(float(out.logprobs[0, 0]), -math.log(3), rel_tol=1e-6)


def test_a_zero_weight_adds_nothing_and_no_gradient():
    logits = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], requires_grad=True)
    out = cross_entropy(logits, torch.tensor([[0, 0]]), torch.tensor([[0.0, 2.0]]))
    ref = torch.log_softmax(torch.tensor([5.0, 0.0, 0.0]), dim=-1)[0]
    assert out.loss.item() == pytest.approx(float(-2 * ref), abs=1e-6)
    out.loss.backward()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0


def test_value_and_gradient_match_log_softmax():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 4, 7, generator=g, dtype=torch.float64, requires_grad=True)
    targets = torch.randint(0, 7, (2, 4), generator=g)
    weights = torch.rand(2, 4, generator=g, dtype=torch.float64)
    out = cross_entropy(logits, targets, weights)
    out.loss.backward()
    got = logits.grad.clone()
    logits.grad = None
    ref = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    (-(weights * ref).sum()).backward()
    assert torch.allclose(out.logprobs.double(), ref.detach())
    assert torch.allclose(got, logits.grad)
