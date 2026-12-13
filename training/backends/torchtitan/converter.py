"""
Tinker Datums -> one microbatch per rank, and the ranks' log-probabilities back to per-request results.

Layout: Tinker's own. model_input has length T and so have target_tokens and weights; the logits at
position t score target_tokens[t], so there is no shift.

A microbatch is one row: a rank's data back to back, then padding. Positions restart at 0 at each
datum, which is how the model tells the data apart (the `varlen` attention reads document boundaries
from them); padding has weight 0 and is marked in the padding mask. Every rank's microbatch has the
same length, so the ranks' collectives line up.

One pass may carry several requests (consecutive passes of one model, coalesced by the backend's
queue). Validation is per request (convert_request): a bad request fails alone, before it can share
a pass.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch

from ...models.requests import Datum
from .config import BACKEND

LOSS_FN = "cross_entropy"
LOSS_INPUTS: Tuple[str, ...] = ("target_tokens", "weights")


@dataclass(frozen=True)
class RequestRows:
    """One request's datums as 1-D tensors."""
    tokens: List[torch.Tensor]    # long [T_i]
    targets: List[torch.Tensor]   # long [T_i]
    weights: List[torch.Tensor]   # float32 [T_i]

    def longest(self) -> int:
        return max(t.numel() for t in self.tokens)


@dataclass(frozen=True)
class Packed:
    """One pass: a microbatch per rank, and where each datum sits."""
    microbatches: List[Dict[str, torch.Tensor]]              # per rank: [S] tensors and `used` [1]
    spans: Tuple[Tuple[Tuple[int, int, int], ...], ...]      # per request, per datum: (rank, offset, length)
    weights: Tuple[Tuple[torch.Tensor, ...], ...]            # per request, per datum

    @property
    def tokens(self) -> int:
        return sum(length for request in self.spans for _, _, length in request)


def convert_request(data: Sequence[Datum], loss_fn: str, vocab_size: int) -> RequestRows:
    """Validate one request's datums and read them as tensors.

    Raises:
        ValueError: another loss, an empty request or datum, image input, a missing or unexpected
            loss input, an input whose length is not the token count, a weight that is not finite,
            or a token or target outside the vocabulary (on a rank each would be a fault on the GPU,
            which fails the model).
    """
    if loss_fn != LOSS_FN:
        raise ValueError(f"loss_fn {loss_fn!r} is not served by the {BACKEND} backend; supported: {LOSS_FN}")
    if not data:
        raise ValueError("the request carries no datums")
    rows = RequestRows(tokens=[], targets=[], weights=[])
    for i, datum in enumerate(data):
        ids = _tokens(datum, i)
        if ids.numel() == 0:
            raise ValueError(f"datum {i}: model_input carries no tokens")
        given = set(datum.loss_fn_inputs)
        if given != set(LOSS_INPUTS):
            missing = sorted(set(LOSS_INPUTS) - given)
            extra = sorted(given - set(LOSS_INPUTS))
            raise ValueError(
                f"datum {i}: {LOSS_FN} on the {BACKEND} backend reads exactly {', '.join(LOSS_INPUTS)}"
                + (f"; missing {', '.join(missing)}" if missing else "")
                + (f"; not read: {', '.join(extra)}" if extra else ""))
        targets = _token_ids(datum.loss_fn_inputs["target_tokens"].values, f"datum {i}: target_tokens")
        weights = torch.tensor(datum.loss_fn_inputs["weights"].values, dtype=torch.float32).reshape(-1)
        for key, values in (("target_tokens", targets), ("weights", weights)):
            if values.numel() != ids.numel():
                raise ValueError(f"datum {i}: {key} has {values.numel()} entries for {ids.numel()} tokens")
        if not bool(torch.isfinite(weights).all()):
            raise ValueError(f"datum {i}: weights holds a value that is not finite")
        for key, values in (("model_input", ids), ("target_tokens", targets)):
            if int(values.min()) < 0 or int(values.max()) >= vocab_size:
                raise ValueError(f"datum {i}: {key} holds a token outside the model's vocabulary of {vocab_size}")
        rows.tokens.append(ids)
        rows.targets.append(targets)
        rows.weights.append(weights)
    return rows


def rank_tokens(requests: Sequence[RequestRows], num_ranks: int) -> int:
    """The length of every rank's microbatch when `requests` share a pass (see pack)."""
    return max(max(_loads(_deal(requests, num_ranks), requests)), 1)


def pack(requests: Sequence[RequestRows], num_ranks: int, context_length: int) -> Packed:
    """One microbatch per rank. The pass's data, in request order, are dealt to the ranks in turn; a
    rank that gets no datum still runs a microbatch, all padding. Padding positions restart every
    `context_length` tokens: a position past it has no entry in the model's position table."""
    dealt = _deal(requests, num_ranks)
    total = max(max(_loads(dealt, requests)), 1)
    per_rank: List[List[Tuple[int, int]]] = [[] for _ in range(num_ranks)]
    offsets = [0] * num_ranks
    spans: List[List[Tuple[int, int, int]]] = [[] for _ in requests]
    for (q, d), rank in dealt.items():
        length = requests[q].tokens[d].numel()
        per_rank[rank].append((q, d))
        spans[q].append((rank, offsets[rank], length))
        offsets[rank] += length
    microbatches = []
    for rank, members in enumerate(per_rank):
        pad = total - offsets[rank]
        padding_mask = torch.zeros(total, dtype=torch.bool)
        padding_mask[offsets[rank]:] = True
        microbatches.append({
            "input": torch.cat([requests[q].tokens[d] for q, d in members] + [torch.zeros(pad, dtype=torch.long)]),
            "labels": torch.cat([requests[q].targets[d] for q, d in members] + [torch.zeros(pad, dtype=torch.long)]),
            "weights": torch.cat([requests[q].weights[d] for q, d in members] + [torch.zeros(pad)]),
            "positions": torch.cat([torch.arange(requests[q].tokens[d].numel()) for q, d in members]
                                   + [torch.arange(pad) % context_length]),
            "padding_mask": padding_mask,
            "used": torch.tensor([offsets[rank]]),
        })
    return Packed(microbatches=microbatches, spans=tuple(tuple(s) for s in spans),
                  weights=tuple(tuple(r.weights) for r in requests))


def per_request(packed: Packed, logprobs: Sequence[torch.Tensor]) -> List[Dict[str, Any]]:
    """Each rank's [S] log-probabilities, in rank order -> one result per request of the pass. A
    request's loss is the sum of weights * -logprob over its data, in float64 on the host: the
    quantity the ranks differentiate, read from the log-probabilities the request returns."""
    results = []
    for spans, weights in zip(packed.spans, packed.weights):
        outputs, loss = [], 0.0
        for (rank, offset, length), w in zip(spans, weights):
            lp = logprobs[rank][offset:offset + length]
            elementwise = -(w.double() * lp.double())
            loss += float(elementwise.sum())
            outputs.append({"logprobs": _tensor(lp), "elementwise_loss": _tensor(elementwise)})
        results.append({
            "loss_fn_output_type": LOSS_FN,
            "loss": loss,
            "metrics": {"loss:sum": loss},
            "loss_fn_outputs": outputs,
            "deferred": False,
        })
    return results


def _deal(requests: Sequence[RequestRows], num_ranks: int) -> Dict[Tuple[int, int], int]:
    """(request, datum) -> rank, in request order."""
    members = [(q, d) for q, request in enumerate(requests) for d in range(len(request.tokens))]
    return {member: k % num_ranks for k, member in enumerate(members)}


def _loads(dealt: Dict[Tuple[int, int], int], requests: Sequence[RequestRows]) -> List[int]:
    loads = [0] * (max(dealt.values()) + 1)
    for (q, d), rank in dealt.items():
        loads[rank] += requests[q].tokens[d].numel()
    return loads


def _token_ids(values: Any, what: str) -> torch.Tensor:
    """`values` as int64, flat. Raises ValueError for a value that is no whole number or does not fit:
    a cast would train on a token the request did not send."""
    try:
        read = torch.as_tensor(values)
    except (RuntimeError, OverflowError, TypeError, ValueError) as e:
        raise ValueError(f"{what} holds a value that is not a token id ({e})") from e
    if read.is_floating_point() and not bool(((read == read.round()) & (read.abs() < 2 ** 53)).all()):
        raise ValueError(f"{what} holds a value that is not a whole number")
    return read.to(torch.long).reshape(-1)


def _tokens(datum: Datum, index: int) -> torch.Tensor:
    mi = datum.model_input
    if mi.chunks:
        if any(c.type == "image" for c in mi.chunks):
            raise ValueError(f"datum {index}: image input is not served by the {BACKEND} backend")
        tokens: List[int] = []
        for c in mi.chunks:
            if c.tokens is None:
                raise ValueError(f"datum {index}: a text chunk carries no tokens")
            tokens.extend(c.tokens)
        return _token_ids(tokens, f"datum {index}: model_input")
    if mi.tokens is not None:
        return _token_ids(mi.tokens, f"datum {index}: model_input")
    if mi.input_ids is not None:
        return _token_ids(mi.input_ids, f"datum {index}: model_input")
    raise ValueError(f"datum {index}: model_input carries no chunks, tokens or input_ids")


def _tensor(values: torch.Tensor) -> Dict[str, Any]:
    return {"data": values.tolist(), "shape": [values.numel()], "dtype": "float32"}
