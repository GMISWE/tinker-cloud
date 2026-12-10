"""The importance ratio of an RL loss, exp(logp - q), guarded against extreme sampling logprobs q."""
from typing import Tuple

import torch

# |logp - q| beyond which the log-ratio is clamped before exp (exp(20) ~ 4.8e8).
RATIO_LOG_CLAMP = 20.0
# An RL loss's metric: the positions of its micro-batch whose log-ratio the clamp changed. A step
# result carries their sum under `:sum`.
CLAMPED_POSITIONS = "clamped_positions"


def importance_ratio(log_prob: torch.Tensor, sampling_logprob: torch.Tensor,
                     active: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(ratio, clamped), each of the inputs' shape.

    Where `active` is False the position is selected out before exp and its ratio is 1: a loss whose
    term there is 0 by its formula cannot turn an extreme q (-inf) into inf * 0. Where it is True the
    log-ratio is clamped to +-RATIO_LOG_CLAMP before exp; `clamped` marks the positions the clamp
    changed, which get no gradient through the ratio."""
    log_ratio = torch.where(active, log_prob - sampling_logprob, 0.0)
    return torch.exp(log_ratio.clamp(-RATIO_LOG_CLAMP, RATIO_LOG_CLAMP)), log_ratio.abs() > RATIO_LOG_CLAMP
