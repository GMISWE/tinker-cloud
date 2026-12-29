"""score_centering against the paper's tail model written out over the whole vocabulary
(Marek & Ryabinin, arXiv:2609.20807) and NeMo RL's published compute_score_centering_term
(importance sampling off), and the drift it removes. CPU only, deterministic:
  pytest tests/unit/backends/automodel/test_losses_score_centering.py"""
import math

import pytest
import torch

from tinkercloud.training.backends.automodel.converter import coalesce, convert_request
from tinkercloud.training.backends.automodel.losses import compute_loss
from tinkercloud.training.core.tensor_values import TOPK_MASK_LOGPROB, TOPK_MASK_TOKEN_ID
from tinkercloud.training.models.requests import Datum

from .test_losses import V, Toy


def sc_datum(tokens, targets, advantages, head_ids, head_lps):
    """A score_centering datum; head_ids/head_lps are [T][K], sent with shape [T, K]."""
    k = len(head_ids[0])
    return Datum.model_validate({"model_input": {"tokens": tokens}, "loss_fn_inputs": {
        "target_tokens": {"data": targets}, "advantages": {"data": advantages},
        "sampler_topk_token_ids": {"data": [i for row in head_ids for i in row], "shape": [len(tokens), k]},
        "sampler_topk_logprobs": {"data": [q for row in head_lps for q in row], "shape": [len(tokens), k]}}})


def sampler_heads(sampler, tokens, sizes, k):
    """Per position, the sampler's `size` most likely ids and their logprobs (float32 as on the wire),
    filled to K with the SDK's empty cell."""
    with torch.no_grad():
        lq = torch.log_softmax(sampler(torch.tensor(tokens)).double(), -1).float()
    ids, lps = [], []
    for t, size in enumerate(sizes):
        top = torch.topk(lq[t], size).indices.tolist()
        ids.append(top + [TOPK_MASK_TOKEN_ID] * (k - size))
        lps.append([float(lq[t, v]) for v in top] + [TOPK_MASK_LOGPROB] * (k - size))
    return ids, lps


def paper_loss(model, tokens, targets, advantages, head_ids, head_lps):
    """-sum_t A_t (lp_t - sum_v sg[qhat_v] log p_v) over the whole vocabulary, qhat the sampler on its head
    and rho * p elsewhere: its gradient is the paper's centered REINFORCE gradient."""
    logp = torch.log_softmax(model(torch.tensor(tokens)).double(), -1)
    loss = torch.zeros((), dtype=torch.float64)
    for t, a in enumerate(advantages):
        if a == 0:
            continue
        head = [(v, q) for v, q in zip(head_ids[t], head_lps[t]) if q != TOPK_MASK_LOGPROB]
        p = logp[t].detach().exp()
        ids = torch.tensor([v for v, _ in head], dtype=torch.long)
        q = torch.tensor([q for _, q in head], dtype=torch.float64).exp()
        rho = max(1 - float(q.sum()), 0.0) / max(1 - float(p[ids].sum()), 1e-6)
        qhat = rho * p
        qhat[ids] = q
        loss = loss - a * (logp[t, targets[t]] - (qhat * logp[t]).sum())
    return loss


def nemo_rl_loss(model, tokens, targets, advantages, head_ids, head_lps):
    """The published code (nemo_rl/algorithms/loss/score_centering.py, mode "off", no replay), with the
    SDK's empty cell as NeMo RL's -inf, added to REINFORCE as its guide says: L = -A * lp + A * C."""
    logp = torch.log_softmax(model(torch.tensor(tokens)).double(), -1)
    sampler = torch.tensor(head_lps, dtype=torch.float64)
    sampler = torch.where(sampler == TOPK_MASK_LOGPROB, -math.inf, sampler)
    adv = torch.tensor(advantages, dtype=torch.float64)
    active = adv != 0
    slots = active.unsqueeze(-1) & ~torch.isneginf(sampler)
    p_log = torch.where(slots, logp.gather(-1, torch.tensor(head_ids)), 0.0)
    q_log = torch.where(slots, sampler.detach(), 0.0)
    p = torch.where(slots, p_log.detach().exp(), 0.0)
    q = torch.where(slots, q_log.exp(), 0.0)
    rho = (1.0 - q.sum(-1)).clamp(min=0.0) / (1.0 - p.sum(-1)).clamp(min=1e-6)
    term = torch.where(active, ((q - rho.unsqueeze(-1) * p).detach() * p_log).sum(-1), 0.0)
    lp = logp.gather(-1, torch.tensor(targets)[:, None]).squeeze(-1)
    return torch.where(active, -adv * lp + adv * term, 0.0).sum()


def test_score_centering_matches_the_paper_and_nemo_rl():
    """Two requests of different K in one pass with a padding row; heads short of K carry the SDK's empty
    cell, which read as a slot puts token 0 in the head; a prompt position has A = 0. No head here covers
    the vocabulary: there 1 - sum q and 1 - sum p are rounding, so rho and the loss's value are too (in
    NeMo RL's code as well), while the gradient is not (the drift test below covers that case)."""
    m, sampler = Toy(seed=4), Toy(seed=9)
    g = torch.Generator().manual_seed(5)
    requests = []
    for n, k, sizes, adv in [(5, 4, [4, 0, 2, 4, 1], [0.0, 1.5, -0.7, 0.3, 2.0]),
                             (3, V, [V - 1, 6, 3], [-1.0, 0.4, 1.1])]:
        tokens = torch.randint(0, V, (n,), generator=g).tolist()
        targets = torch.randint(0, V, (n,), generator=g).tolist()
        requests.append((tokens, targets, adv, *sampler_heads(sampler, tokens, sizes, k)))
    b = coalesce([convert_request([sc_datum(*r)], "score_centering") for r in requests], 3)

    out = compute_loss(m(b.input_ids), b)
    out.loss.backward()
    got = m.E.grad.clone()

    for reference in (paper_loss, nemo_rl_loss):
        m.E.grad = None
        ref = sum(reference(m, *r) for r in requests)
        ref.backward()
        assert torch.allclose(got, m.E.grad, rtol=1e-4, atol=1e-6), reference.__name__
    nemo_value = float(sum(nemo_rl_loss(m, *r) for r in requests).detach())
    assert math.isclose(float(out.loss), nemo_value, rel_tol=1e-5, abs_tol=1e-6)
    assert float(out.row_loss[2]) == 0.0   # the padding row


@pytest.mark.parametrize("k,drift", [(V, False), (0, True)])
def test_a_constant_advantage_drifts_only_without_centering(k, drift):
    """The bias score centering removes. Each sampled token y of one position is a datum weighted by the
    sampler's q_y, so the summed gradient is the expected one. With a constant advantage it should be zero;
    plain REINFORCE (no head, K = 0) instead pushes the model toward the sampler when q != p."""
    m, sampler = Toy(seed=4), Toy(seed=9)
    with torch.no_grad():
        q = torch.softmax(sampler(torch.tensor([3])).double(), -1)[0]
    ids, lps = sampler_heads(sampler, [3], [k], k)
    datums = [sc_datum([3], [y], [float(q[y])], ids, lps) for y in range(V)]
    b = coalesce([convert_request(datums, "score_centering")], 1)
    compute_loss(m(b.input_ids), b).loss.backward()
    norm = float(m.E.grad.norm())
    assert (norm > 0.1) if drift else (norm < 1e-6), norm


def test_the_top_k_inputs_are_k_per_token_and_logprobs_are_not_read():
    ids, lps = [[1, 2], [3, 4]], [[-0.5, -1.0], [-0.2, -2.0]]
    convert_request([sc_datum([1, 2], [2, 3], [1.0, 1.0], ids, lps)], "score_centering")
    with pytest.raises(ValueError, match="not K per token"):
        convert_request([sc_datum([1, 2], [2, 3], [1.0, 1.0], [[1, 2, 3]], [[-0.5, -1.0, -1.5]])], "score_centering")
    with pytest.raises(ValueError, match="sampler_topk_token_ids has 2 per token, sampler_topk_logprobs 1"):
        convert_request([sc_datum([1, 2], [2, 3], [1.0, 1.0], ids, [[-0.5], [-0.2]])], "score_centering")
    d = sc_datum([1, 2], [2, 3], [1.0, 1.0], ids, lps)
    d.loss_fn_inputs["logprobs"] = d.loss_fn_inputs["advantages"]
    with pytest.raises(ValueError, match="not read: logprobs"):
        convert_request([d], "score_centering")
