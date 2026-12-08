from dataclasses import dataclass

import torch

from ...core.loss_registry import CISPO_CLIP_HIGH, CISPO_CLIP_LOW

RATIO_LOG_CLAMP = 20.0


@dataclass(frozen=True)
class LossResult:
    loss: torch.Tensor
    logprobs: torch.Tensor


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """`logits` [..., V] and `targets` [...] -> log p(targets) at the same index."""
    values = logits.float()
    chosen = values.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return chosen - torch.logsumexp(values, dim=-1)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> LossResult:
    """Weighted sum of -log p(target). A weight of 0 drops that position from the sum and the gradient."""
    logprobs = token_logprobs(logits, targets)
    loss = -(weights.float() * logprobs).sum()
    return LossResult(loss=loss, logprobs=logprobs.detach())


def _zero(like: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=like.dtype, device=like.device)


def _policy_ratio(logprobs: torch.Tensor, sampling_logprobs: torch.Tensor, advantages: torch.Tensor):
    advantages = advantages.float()
    active = advantages != 0
    log_ratio = torch.where(active, logprobs - sampling_logprobs.float(), _zero(logprobs))
    ratio = torch.exp(log_ratio.clamp(-RATIO_LOG_CLAMP, RATIO_LOG_CLAMP))
    return ratio, advantages, active


def _masked(logprobs: torch.Tensor, terms: torch.Tensor, active: torch.Tensor) -> LossResult:
    return LossResult(loss=torch.where(active, terms, _zero(terms)).sum(), logprobs=logprobs.detach())


def importance_sampling(logits: torch.Tensor, targets: torch.Tensor,
                        sampling_logprobs: torch.Tensor, advantages: torch.Tensor) -> LossResult:
    """-sum exp(log p - log q) * advantage."""
    logprobs = token_logprobs(logits, targets)
    ratio, advantages, active = _policy_ratio(logprobs, sampling_logprobs, advantages)
    return _masked(logprobs, -(ratio * advantages), active)


def ppo(logits: torch.Tensor, targets: torch.Tensor, sampling_logprobs: torch.Tensor,
        advantages: torch.Tensor, clip_low: float, clip_high: float) -> LossResult:
    """-sum min(r * A, clip(r, low, high) * A), with r = exp(log p - log q)."""
    logprobs = token_logprobs(logits, targets)
    ratio, advantages, active = _policy_ratio(logprobs, sampling_logprobs, advantages)
    clipped = ratio.clamp(clip_low, clip_high)
    terms = -torch.minimum(ratio * advantages, clipped * advantages)
    return _masked(logprobs, terms, active)


def cispo(logits: torch.Tensor, targets: torch.Tensor, sampling_logprobs: torch.Tensor,
          advantages: torch.Tensor, clip_low: float = CISPO_CLIP_LOW,
          clip_high: float = CISPO_CLIP_HIGH) -> LossResult:
    """-sum clip(r).detach() * log p * advantage. The ratio scales the gradient and does not receive one."""
    logprobs = token_logprobs(logits, targets)
    ratio, advantages, active = _policy_ratio(logprobs, sampling_logprobs, advantages)
    terms = -(ratio.clamp(clip_low, clip_high).detach() * logprobs * advantages)
    return _masked(logprobs, terms, active)
