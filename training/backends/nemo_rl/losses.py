"""Tinker-owned loss functions for the NeMo RL backend."""

import torch
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn, NLLLossFn

from ..common.importance_ratio import CLAMPED_POSITIONS, RATIO_LOG_CLAMP, importance_ratio
from .loss_config import NO_CLIP, NO_GRAD_CLIP, TINKER_PG_LOSS_DEFAULTS  # noqa: F401  (re-exported)


class TinkerSumCELoss(NLLLossFn):
    """Pure-sum cross-entropy: L = sum(-logprob * weight), no token-count mean.

    Tinker's `cross_entropy` contract (and forward_backward_custom, which routes
    DPO/custom losses through it) requires a pure sum so the client owns
    normalization; Miles honors this via `_loss_norm_total=1`. NeMo RL's NLLLossFn
    divides by `global_valid_toks` (a mean), which mis-scales the gradient — and
    for the custom-loss path that divisor is a sum of real-valued gradient
    coefficients, not a token count (BUG-015). We reuse NLLLossFn's logprob gather
    verbatim and only force the normalization factor to 1 (pure sum). The
    parameter names are the parent's: NeMo RL calls the loss by keyword.
    """

    def __call__(self, next_token_logprobs, data, global_valid_seqs, global_valid_toks, **kwargs):
        one = torch.ones_like(global_valid_toks)
        loss, metrics = super().__call__(next_token_logprobs=next_token_logprobs, data=data,
                                         global_valid_seqs=global_valid_seqs, global_valid_toks=one, **kwargs)
        # per-token logprobs for the optimizer step's loss_fn_outputs
        metrics["_curr_logprobs"] = next_token_logprobs.detach().cpu()
        return loss, metrics


class TinkerSumPGLoss(ClippedPGLossFn):
    """Pure-sum policy-gradient loss: -sum(ratio * A) over masked tokens.

    Same reason as TinkerSumCELoss: the contract is a sum the client owns;
    ClippedPGLossFn divides by the global token count. Force both
    normalization factors to 1 and reuse everything else (clip, KL).
    `cfg` is the ClippedPGLossConfig field dict the builder writes.

    ClippedPGLossFn's ratio exp(curr - prev_logprobs) is unguarded (a -inf
    sampling logprob gives inf, and NaN at advantage 0), so where the log-ratio
    is beyond the clamp prev_logprobs is rewritten to give the ratio verl and
    automodel use (`importance_ratio`); the count goes out as CLAMPED_POSITIONS.
    The parent's sampler-against-trainer diagnostics read the rewritten values.
    """

    def __init__(self, cfg: dict):
        super().__init__(ClippedPGLossConfig(**cfg))

    def __call__(self, next_token_logprobs, data, global_valid_seqs, global_valid_toks):
        one_s = torch.ones_like(global_valid_seqs)
        one_t = torch.ones_like(global_valid_toks)
        prev_logprobs, clamped = _guarded_sampling_logprobs(next_token_logprobs, data)
        guarded = {**data, "prev_logprobs": prev_logprobs}
        loss, metrics = super().__call__(next_token_logprobs=next_token_logprobs, data=guarded,
                                         global_valid_seqs=one_s, global_valid_toks=one_t)
        # per-token logprobs for the optimizer step's loss_fn_outputs, as the CE loss returns them
        metrics["_curr_logprobs"] = next_token_logprobs.detach().cpu()
        metrics[CLAMPED_POSITIONS] = clamped
        return loss, metrics


def _guarded_sampling_logprobs(curr_logprobs, data):
    """(prev_logprobs [B, S] whose exp(curr - prev[:, 1:]) is importance_ratio's ratio, gradient included;
    how many positions the clamp changed). A position counts where it is masked in and its advantage is
    nonzero. Where the log-ratio is within the clamp the sampling logprob is kept as it came."""
    prev = data["prev_logprobs"]
    active = (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1) != 0) & (data["advantages"][:, 1:] != 0)
    ratio, clamped = importance_ratio(curr_logprobs, prev[:, 1:], active)
    within = (curr_logprobs - prev[:, 1:]).abs() <= RATIO_LOG_CLAMP
    guarded = torch.where(within, prev[:, 1:], curr_logprobs - ratio.log())
    return torch.cat([prev[:, :1], guarded], dim=1), int(clamped.sum())
