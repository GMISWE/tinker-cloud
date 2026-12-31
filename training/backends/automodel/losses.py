"""
Tinker's losses from logits (R10), on one rank's shard of a converter Batch.

Contract (API-CONTRACT F2, BUG-017): a per-token SUM, no mean, at T=1.
  cross_entropy:        -sum_t w_t * lp_t
  importance_sampling:  -sum_t exp(lp_t - q_t) * A_t
  ppo:                  -sum_t min(r_t * A_t, clip(r_t, low, high) * A_t),  r_t = exp(lp_t - q_t)
  gspo:                 -sum_t min(s_t * A_t, clip(s_t, low, high) * A_t),
                        s = exp(mean over M of (sg[lp_t] - q_t)), s_t = s * exp(lp_t - sg[lp_t]),
                        M = the positions sequence_ratio_mask marks (Tinker's reference code,
                        tinker-docs /tinker/losses/gspo/), the mean clamped to
                        +-RATIO_LOG_CLAMP before exp (the reference has no clamp)
  score_centering:      -sum_t A_t * (lp_t - C_t),  C_t = sum_{v in H_t} sg[q_v - rho_t * p_v] * log p_v,
                        rho_t = max(1 - sum_H q, 0) / max(1 - sum_H p, 1e-6)
                        REINFORCE with score centering, importance sampling off (Marek & Ryabinin,
                        arXiv:2609.20807; NeMo RL's compute_score_centering_term, mode "off"). H_t is
                        the sampler's top-k head at t (sampler_topk_token_ids; a slot whose
                        sampler_topk_logprobs is -inf is absent), q_v its probabilities there, p_v the
                        model's. The tail outside H_t is modeled as rho_t * p_v, so the gradient of C_t
                        is the score expected under the sampler.
lp_t is the model's logprob of target_tokens[t] from the logits at position t
(the converter's layout: no shift). q_t are the sampler's logprobs.

Positions past a row's length (and padding rows) are selected out with
torch.where before exp, so they add exactly 0 to the loss and the gradient and
cannot turn into NaN. So are RL positions with A_t = 0: their term is 0 by the
formula, and selecting it keeps an extreme q_t (e.g. -inf) from becoming inf * 0.
Where A_t != 0, the log-ratio lp_t - q_t is clamped to +-RATIO_LOG_CLAMP before
exp (as SkyRL's and verl's PPO do): beyond it the ratio is > 4.8e8, the term is
meaningless, and an overflow would put inf/NaN into the gradients and from there
into the optimizer state. A clamped position gets no gradient, and every row
reports how many it had (`clamped`), so the deviation is visible in the metrics.
The selection and the clamp are `common/importance_ratio.py`'s.

cispo: -sum_t clip(exp(lp_t - q_t), low, high).detach() * lp_t * A_t. The clipped
ratio is detached, so gradients flow only through lp_t; the ratio itself carries
no gradient. CISPO defaults to a disabled lower bound and an upper cap of 4.0.

compute_loss returns this shard's sum. Ranks average gradients (FSDP2), so the
worker scales the loss by the rank count before backward; the average of the
scaled shard gradients is then the gradient of the one sum over all rows.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, assert_never

import torch

from ..common.importance_ratio import RATIO_LOG_CLAMP, importance_ratio
from .converter import Batch, LossFn

# Rows of [S, V] logits upcast to fp32 at a time in token_logprobs.
DEFAULT_CHUNK_TOKENS = 1024


class _TokenLogprob(torch.autograd.Function):
    """lp[n, m] = x[n, t_nm] - logsumexp(x[n]) over [N, V] logits and [N, M]
    targets, in fp32, chunked.

    Saves the logits as given and the [N] logsumexp; backward recomputes the
    softmax per chunk (grad x[n] = sum_m g_nm * (onehot(t_nm) - softmax(x[n]))),
    so no fp32 [N, V] tensor outlives a chunk."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, chunk: int) -> torch.Tensor:
        n = logits.shape[0]
        lp = torch.empty(targets.shape, dtype=torch.float32, device=logits.device)
        lse = torch.empty(n, dtype=torch.float32, device=logits.device)
        for s in range(0, n, chunk):
            x = logits[s:s + chunk].float()
            lse[s:s + chunk] = torch.logsumexp(x, dim=-1)
            lp[s:s + chunk] = x.gather(1, targets[s:s + chunk]) - lse[s:s + chunk, None]
        ctx.save_for_backward(logits, targets, lse)
        ctx.chunk = chunk
        return lp

    @staticmethod
    def backward(ctx, grad_lp: torch.Tensor):
        logits, targets, lse = ctx.saved_tensors
        grad = torch.empty_like(logits)
        for s in range(0, logits.shape[0], ctx.chunk):
            g = grad_lp[s:s + ctx.chunk]
            p = torch.exp(logits[s:s + ctx.chunk].float() - lse[s:s + ctx.chunk, None])
            p.mul_(-g.sum(dim=1, keepdim=True))
            p.scatter_add_(1, targets[s:s + ctx.chunk], g)
            grad[s:s + ctx.chunk] = p.to(logits.dtype)
        return grad, None, None


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor,
                   chunk_tokens: int = DEFAULT_CHUNK_TOKENS) -> torch.Tensor:
    """[R, S, V] logits, [R, S] or [R, S, M] targets -> fp32 logprobs of the
    targets, in the targets' shape."""
    r, s, v = logits.shape
    lp = _TokenLogprob.apply(logits.reshape(r * s, v), targets.reshape(r * s, -1), chunk_tokens)
    return lp.reshape(targets.shape)


def _centering(head_lp: torch.Tensor, sampler_lp: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """[R, S] C_t of score_centering (module docstring) from the model's [R, S, K] logprobs at the
    sampler's head ids and the sampler's own there. A slot is absent where the sampler's logprob is
    -inf or the position is inactive; its logprobs are selected out before exp."""
    slots = active[..., None] & ~torch.isneginf(sampler_lp)
    p_log = torch.where(slots, head_lp, 0.0)
    q_log = torch.where(slots, sampler_lp, 0.0)
    p = torch.where(slots, p_log.detach().exp(), 0.0)
    q = torch.where(slots, q_log.exp(), 0.0)
    # the clamps are NeMo RL's (score_centering.py): a head heavier than 1 leaves no sampler tail,
    # and the model's tail mass is floored at 1e-6
    rho = (1.0 - q.sum(-1)).clamp(min=0.0) / (1.0 - p.sum(-1)).clamp(min=1e-6)
    return ((q - rho[..., None] * p).detach() * p_log).sum(-1)


@dataclass(frozen=True)
class LossOutput:
    loss: torch.Tensor           # scalar, this shard's sum, carries the graph
    row_loss: torch.Tensor       # [R] detached: each row's sum (padding rows 0)
    logprobs: torch.Tensor       # [R, S] detached: lp_t (0 past each length)
    elementwise: torch.Tensor    # [R, S] detached: each position's term of the sum
    clamped: torch.Tensor        # [R] detached: positions whose log-ratio was clamped (0 for CE)
    seq_log_ratio: torch.Tensor  # [R] detached: gspo's log s per row (0 for the other losses)
    seq_clipped: torch.Tensor    # [R] detached: 1 where gspo's s fell outside the clip range


def compute_loss(logits: torch.Tensor, shard: Batch,
                 clip: Optional[Tuple[float, float]] = None,
                 chunk_tokens: int = DEFAULT_CHUNK_TOKENS) -> LossOutput:
    """The shard's loss for shard.loss_fn. `clip` = (low, high) ratio bounds,
    required for ppo, cispo and gspo and refused for the others."""
    clipped_loss = shard.loss_fn in (LossFn.PPO, LossFn.CISPO, LossFn.GSPO)
    if clipped_loss != (clip is not None):
        raise ValueError(f"clip bounds are {'required' if clipped_loss else 'not taken'} by {shard.loss_fn.value}")
    width = shard.input_ids.shape[1]
    device = logits.device
    valid = torch.arange(width, device=device)[None, :] < shard.lengths.to(device)[:, None]
    inputs = {k: v.to(device) for k, v in shard.inputs.items()}
    scored = inputs["target_tokens"][..., None]
    if shard.loss_fn is LossFn.SCORE_CENTERING:   # the sampler's head, in the same pass over the logits
        scored = torch.cat([scored, inputs["sampler_topk_token_ids"]], dim=-1)
    scored_lp = token_logprobs(logits, scored, chunk_tokens)
    lp = scored_lp[..., 0]
    zero = torch.zeros((), dtype=torch.float32, device=device)
    seq_log_ratio = torch.zeros(lp.shape[0], dtype=torch.float32, device=device)
    seq_clipped = torch.zeros(lp.shape[0], dtype=torch.float32, device=device)

    if shard.loss_fn is LossFn.CROSS_ENTROPY:
        active = valid
        terms = -inputs["weights"] * lp
        clamped = torch.zeros(lp.shape[0], dtype=torch.float32, device=device)
    elif shard.loss_fn in (LossFn.IMPORTANCE_SAMPLING, LossFn.PPO, LossFn.CISPO):
        adv = inputs["advantages"]
        active = valid & (adv != 0)
        ratio, over_clamp = importance_ratio(lp, inputs["logprobs"], active)
        clamped = over_clamp.sum(dim=1).float()
        if shard.loss_fn is LossFn.PPO:
            assert clip is not None  # checked on entry
            low, high = clip
            terms = -torch.minimum(ratio * adv, ratio.clamp(low, high) * adv)
        elif shard.loss_fn is LossFn.CISPO:
            assert clip is not None  # checked on entry
            low, high = clip
            terms = -(ratio.clamp(low, high).detach() * lp * adv)
        else:
            terms = -(ratio * adv)
    elif shard.loss_fn is LossFn.GSPO:
        assert clip is not None  # checked on entry
        low, high = clip
        adv = inputs["advantages"]
        active = valid
        in_ratio = valid & (inputs["sequence_ratio_mask"] != 0)
        token_log_ratio = torch.where(in_ratio, lp.detach() - inputs["logprobs"], zero)
        # a real row marks >= 1 position (the converter refuses none); padding rows mark 0
        raw_log_ratio = token_log_ratio.sum(dim=1) / in_ratio.sum(dim=1).clamp(min=1)
        # The mean is clamped as the per-token losses clamp their log-ratio. A sampler's -inf (which the API
        # accepts in logprobs) or a finite q such as -1e30 made it inf and the ratio inf: every gradient of
        # the pass was NaN, and the loss NaN with a position at A = 0 (inf * 0), inf with A < 0, and finite
        # with every A > 0, so that pass reported success (test_losses_gspo.py). A mean within the clamp is
        # Tinker's value unchanged.
        seq_log_ratio = raw_log_ratio.clamp(-RATIO_LOG_CLAMP, RATIO_LOG_CLAMP)
        ratio = torch.exp(seq_log_ratio[:, None] + lp - lp.detach())
        terms = -torch.minimum(ratio * adv, ratio.clamp(low, high) * adv)
        # every marked position of a clamped row carries the clamped ratio
        clamped = torch.where(raw_log_ratio.abs() > RATIO_LOG_CLAMP, in_ratio.sum(dim=1), 0).float()
        s = torch.exp(seq_log_ratio)
        seq_clipped = (((s < low) | (s > high)) & (shard.lengths.to(device) > 0)).float()
    elif shard.loss_fn is LossFn.SCORE_CENTERING:
        adv = inputs["advantages"]
        active = valid & (adv != 0)
        terms = -adv * (lp - _centering(scored_lp[..., 1:], inputs["sampler_topk_logprobs"], active))
        clamped = torch.zeros(lp.shape[0], dtype=torch.float32, device=device)
    else:
        assert_never(shard.loss_fn)  # a new LossFn member needs a branch here; pyright enforces it

    terms = torch.where(active, terms, zero)
    row = terms.sum(dim=1)
    return LossOutput(
        loss=row.sum(),
        row_loss=row.detach(),
        logprobs=torch.where(valid, lp, zero).detach(),
        elementwise=terms.detach(),
        clamped=clamped.detach(),
        seq_log_ratio=seq_log_ratio.detach(),
        seq_clipped=seq_clipped.detach(),
    )
