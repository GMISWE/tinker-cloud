"""Shared trace ingredients.

The recorded results JSONs were made on exactly these tokens: a changed generator makes
new results incomparable with them.
"""

import math

from gates.comparators import Comparison, rel_diff


def grad_norm(row: dict) -> float:
    """The row's norm; NaN when optim_step reported none, since comparators take numbers only."""
    return float("nan") if row["grad_norm"] is None else row["grad_norm"]


def compare_grad_norms(rows: list[dict], comparator) -> float:
    """Annotate each arm against the reference without changing the recorded norms."""
    ref = grad_norm(rows[0])
    for row in rows[1:]:
        norm = grad_norm(row)
        cmp: Comparison = comparator(ref, norm)
        row["bit_identical"] = cmp.passed
        row["rel_diff"] = rel_diff(ref, norm) if ref else float("nan")
    return ref


def arms_without_gradient(rows: list[dict]) -> list[str]:
    """The arms whose grad_norm carries no comparison: the reference needs a gradient
    of its own, every other arm a finite number to compare with it."""
    reference, compared = rows[0], rows[1:]
    reference_norm = grad_norm(reference)
    missing = [] if math.isfinite(reference_norm) and reference_norm > 0 else [reference["arm"]]
    return missing + [row["arm"] for row in compared if not math.isfinite(grad_norm(row))]


def synthetic_token_rows(n: int, seq: int, vocab: int = 50000) -> list[list[int]]:
    return [
        [(1000 + i * 7919 + j * 104729) % vocab for j in range(seq)]
        for i in range(n)
    ]


def synthetic_lm_datums(n: int, seq: int):
    import torch
    from tinker import types

    out = []
    for toks in synthetic_token_rows(n, seq):
        inp, tgt = toks[:-1], toks[1:]
        out.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(inp),
                loss_fn_inputs={
                    "weights": types.TensorData.from_torch(
                        torch.ones(len(inp), dtype=torch.float32)
                    ),
                    "target_tokens": types.TensorData.from_torch(
                        torch.tensor(tgt, dtype=torch.long)
                    ),
                },
            )
        )
    return out
