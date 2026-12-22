"""Tinker-owned loss functions for the NeMo RL backend.

Both losses return, per row of the batch they are called on, the logprobs they trained on (`CURR_LOGPROBS_KEY`,
a "token" output) and the row's own loss (`ROW_LOSS`, a "sample" output) under NeMo RL's `ROW_OUTPUTS_KEY`.
The split train API hands these back from every `train_microbatch` call, which is how a `forward_backward`
returns its datums' logprobs and its `loss:sum` at once. Their objective reduction divides by 1, also at
`finish_train_step`, which scales the step's gradients by the reduction's divisor: Tinker's losses are
per-token sums the client normalizes.
"""
from dataclasses import dataclass, field
from typing import List

import torch
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn, NLLLossFn
from nemo_rl.algorithms.loss.interfaces import (
    CURR_LOGPROBS_KEY,
    ROW_OUTPUTS_KEY,
    GlobalTokenMeanReduction,
    MetricNormalizer,
)

from ..common.importance_ratio import CLAMPED_POSITIONS, RATIO_LOG_CLAMP, importance_ratio
from .loss_config import NO_CLIP, NO_GRAD_CLIP, ROW_CLAMPED, ROW_LOSS, TINKER_PG_LOSS_DEFAULTS  # noqa: F401  (re-exported)
from .loss_config import weighted_tokens_per_row


@dataclass(frozen=True)
class _SumReduction(GlobalTokenMeanReduction):
    """The masked token sum of GlobalTokenMeanReduction with divisor 1 (NeMo RL has no sum reduction)."""

    def loss_divisor(self, *, global_valid_toks, global_valid_seqs, global_objective_denominator):
        return torch.ones_like(global_valid_toks)

    def local_counts(self, data):
        """The parent's counts with the token count of `weighted_tokens_per_row`: the DTensor worker refuses
        a step whose count is not positive, and the parent's count is the sum of the weights."""
        sample_mask = data["sample_mask"].float()
        weighted = weighted_tokens_per_row(data)
        sequences, tokens = sample_mask.sum(), weighted.sum()
        return sequences, tokens, self.denominator_contribution(
            data, valid_tokens_per_response=weighted, sequence_count=sequences, token_count=tokens)


@dataclass(frozen=True)
class _RowSumReduction(_SumReduction):
    """_SumReduction that also keeps, in `rows`, each reduced term's per-row sums of the current call; the
    loss clears it before a call and adds its entries after. Every term of ClippedPGLossFn's objective is
    reduced here (actor, KL and score-centering terms, `loss_functions.py`); the row losses summing to the
    scalar loss is tested."""

    rows: List[torch.Tensor] = field(default_factory=list, compare=False)

    def reduce(self, values, *, token_mask, sample_mask, mask, denominator, per_response_weights):
        self.rows.append((values * mask).sum(-1).detach() / denominator)
        return super().reduce(values, token_mask=token_mask, sample_mask=sample_mask, mask=mask,
                              denominator=denominator, per_response_weights=per_response_weights)


def _token_rows(logprobs: torch.Tensor) -> list:
    return list(logprobs.detach().float().cpu().unbind(0))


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

    def __init__(self):
        super().__init__()
        self.objective_reduction = _SumReduction()
        self.row_output_kinds = {CURR_LOGPROBS_KEY: "token", ROW_LOSS: "sample"}
        # the parent's loss is a token mean; this one is divided like the gradient, by 1
        self.metric_normalizations["loss"] = MetricNormalizer.LOSS_DIVISOR

    def __call__(self, next_token_logprobs, data, global_valid_seqs, global_valid_toks, **kwargs):
        one = torch.ones_like(global_valid_toks)
        loss, metrics = super().__call__(next_token_logprobs=next_token_logprobs, data=data,
                                         global_valid_seqs=global_valid_seqs, global_valid_toks=one, **kwargs)
        mask = data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)
        row_loss = -(next_token_logprobs * mask).sum(-1)
        metrics[ROW_OUTPUTS_KEY] = {CURR_LOGPROBS_KEY: _token_rows(next_token_logprobs),
                                    ROW_LOSS: row_loss.detach().float().cpu().tolist()}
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
    automodel use (`importance_ratio`); the count goes out as CLAMPED_POSITIONS,
    and per row as ROW_CLAMPED. The parent's sampler-against-trainer diagnostics
    read the rewritten values.
    """

    def __init__(self, cfg: dict):
        super().__init__(ClippedPGLossConfig(**cfg), return_curr_logprobs=True)
        self.objective_reduction = _RowSumReduction()
        self.row_output_kinds = {**self.row_output_kinds, ROW_LOSS: "sample", ROW_CLAMPED: "sample"}
        # a raw count: the finish sums it over the step's microbatches and ranks
        self.metric_normalizations[CLAMPED_POSITIONS] = MetricNormalizer.NONE

    def __call__(self, next_token_logprobs, data, global_valid_seqs, global_valid_toks):
        one_s = torch.ones_like(global_valid_seqs)
        one_t = torch.ones_like(global_valid_toks)
        prev_logprobs, clamped = _guarded_sampling_logprobs(next_token_logprobs, data)
        guarded = {**data, "prev_logprobs": prev_logprobs}
        self.objective_reduction.rows.clear()
        loss, metrics = super().__call__(next_token_logprobs=next_token_logprobs, data=guarded,
                                         global_valid_seqs=one_s, global_valid_toks=one_t)
        row_loss = torch.stack(self.objective_reduction.rows).sum(0)
        self.objective_reduction.rows.clear()
        metrics[CLAMPED_POSITIONS] = int(clamped.sum())
        metrics[ROW_OUTPUTS_KEY] = {**metrics[ROW_OUTPUTS_KEY],
                                    ROW_LOSS: row_loss.float().cpu().tolist(),
                                    ROW_CLAMPED: clamped.float().cpu().tolist()}
        return loss, metrics


def _guarded_sampling_logprobs(curr_logprobs, data):
    """(prev_logprobs [B, S] whose exp(curr - prev[:, 1:]) is importance_ratio's ratio, gradient included;
    how many positions of each row the clamp changed, [B]). A position counts where it is masked in and its
    advantage is nonzero. Where the log-ratio is within the clamp the sampling logprob is kept as it came."""
    prev = data["prev_logprobs"]
    active = (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1) != 0) & (data["advantages"][:, 1:] != 0)
    ratio, clamped = importance_ratio(curr_logprobs, prev[:, 1:], active)
    within = (curr_logprobs - prev[:, 1:]).abs() <= RATIO_LOG_CLAMP
    guarded = torch.where(within, prev[:, 1:], curr_logprobs - ratio.log())
    return torch.cat([prev[:, :1], guarded], dim=1), clamped.sum(-1)
