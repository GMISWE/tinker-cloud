"""Rebuilds the training dataset from an emitted dataset_spec, without the native
framework, so the two datasets can be compared byte for byte: the first stage
of certifying a lifted program.

The renderer is passed in, so the rules here are tested without a tokenizer
download; a caller binds the real tokenizer and template. Content and order
are judged apart: order depends on the framework's random-number internals,
so a dataset with the same samples in another order gets its own verdict.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lift import ir

# A rendered message region: (role, token_ids). The per-message region
# structure mirrors nemo_rl's message_log so masks align per message.
Region = tuple[str, list[int]]
RenderFn = Callable[[list[dict]], list[Region]]  # messages -> regions


@dataclass(frozen=True)
class BuiltSample:
    token_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]
    sample_ok: bool  # False = over-length under mask_out policy


def build_sample(
    messages: list[dict],
    render: RenderFn,
    train_on: str,
    max_length: int,
    overlength_policy: str,
) -> BuiltSample:
    regions = render(messages)
    length = sum(len(region_ids) for _, region_ids in regions)

    if length > max_length:
        if overlength_policy == ir.OverlengthPolicy.MASK_OUT:
            # as nemo_rl's sft_processor does: keep a stub of each message, out of the loss
            stub_length = max(0, min(4, max_length // max(1, len(regions))))
            stub_ids = [token for _, region_ids in regions for token in region_ids[:stub_length]]
            return BuiltSample(tuple(stub_ids), tuple(0 for _ in stub_ids), sample_ok=False)
        regions = _truncate_regions(regions, max_length)

    token_ids: list[int] = []
    loss_mask: list[int] = []
    last = len(regions) - 1
    for index, (role, region_ids) in enumerate(regions):
        if train_on == "final":
            in_loss = index == last
        elif train_on == "all":
            in_loss = True
        else:
            in_loss = role == train_on
        token_ids.extend(region_ids)
        loss_mask.extend([1 if in_loss else 0] * len(region_ids))
    return BuiltSample(tuple(token_ids), tuple(loss_mask), sample_ok=True)


def _truncate_regions(regions: list[Region], max_length: int) -> list[Region]:
    kept: list[Region] = []
    remaining = max_length
    for role, region_ids in regions:
        length = min(len(region_ids), remaining)
        kept.append((role, region_ids[:length]))
        remaining -= length
        if remaining == 0:
            break
    return kept


def build_dataset(
    samples: list[BuiltSample], batch_size: int
) -> list[list[BuiltSample]]:
    return [samples[i : i + batch_size] for i in range(0, len(samples), batch_size)]


@dataclass
class IdentityReport:
    content_match: bool  # multiset of (token_ids, loss_mask) pairs identical
    order_match: bool  # additionally, identical order
    n_built: int
    n_native: int
    first_divergence: str = ""

    @property
    def verdict(self) -> str:
        if self.content_match and self.order_match:
            return "IDENTICAL"
        if self.content_match:
            return "CONTENT-IDENTICAL (order differs: declared T, grade via order_perm)"  # T: a ledger TRANSFORM
        return "MISMATCH"


def dataset_identity(
    built: list[BuiltSample], native: list[tuple[tuple[int, ...], tuple[int, ...]]]
) -> IdentityReport:
    """native: [(token_ids, loss_mask)] as exported from the framework side."""
    rebuilt = [(sample.token_ids, sample.loss_mask) for sample in built]
    report = IdentityReport(
        content_match=sorted(rebuilt) == sorted(native),
        order_match=rebuilt == native,
        n_built=len(rebuilt),
        n_native=len(native),
    )
    if not report.content_match:
        only_rebuilt = next(iter(set(rebuilt) - set(native)), None)
        only_native = next(iter(set(native) - set(rebuilt)), None)
        report.first_divergence = (
            f"built-only sample len={len(only_rebuilt[0]) if only_rebuilt else '-'}; "
            f"native-only sample len={len(only_native[0]) if only_native else '-'}"
        )
    return report
