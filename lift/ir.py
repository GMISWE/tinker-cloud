"""TrainIR: typed, immutable, content-hashed terms for lifted training programs.

A Program says what a training run computes, apart from how an engine runs it:
the training dataset, the evaluation dataset, the loss, the optimizer, the
learning-rate schedule and the points where it evaluates and saves. Two configs that lift to the same Program
are the same training program.

Carrier rules: every node is a frozen dataclass; nothing here imports a
framework; a node's provenance (Loc) never enters its hash; there are no
binders (Nested introduces the current group, and CurGroup is legal only
beneath it).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from enum import Enum, StrEnum
from typing import Union


@dataclass(frozen=True)
class Loc:
    """Provenance: the source file and key a node was lifted from. Not hashed."""

    src: str = ""
    key: str = ""


NOLOC = Loc()


class Node:
    """Mixin for IR nodes: canonical form, content hash, child traversal."""
    loc: Loc  # every concrete node dataclass declares it (default NOLOC)

    def canon(self) -> dict:
        """The node as plain data: its class name under "_", then every field but loc."""
        canonical: dict = {"_": type(self).__name__}
        for field in fields(self):  # type: ignore[arg-type]
            if field.name == "loc":
                continue
            canonical[field.name] = _canon_value(getattr(self, field.name))
        return canonical

    @property
    def hash(self) -> str:
        text = json.dumps(self.canon(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

    def children(self) -> Iterator[Node]:
        for field in fields(self):  # type: ignore[arg-type]
            value = getattr(self, field.name)
            if isinstance(value, Node):
                yield value
            elif isinstance(value, tuple):
                for item in value:
                    if isinstance(item, Node):
                        yield item


def _canon_value(value):
    if isinstance(value, Node):
        return value.canon()
    if isinstance(value, StrEnum):
        return value.value  # the same text as the plain string it compares equal to
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, tuple):
        return [_canon_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonicalizable value in IR: {type(value).__name__}")


def walk(node: Node) -> Iterator[Node]:
    """The node, then every node beneath it, depth first."""
    yield node
    for child in node.children():
        yield from walk(child)


# --- partitions and index sets -------------------------------------------------


@dataclass(frozen=True)
class Partition(Node):
    """A grouping of the step's tokens. attr names the execution attribute that
    defines the groups (micro-batch, data-parallel shard); None means the data
    defines them. A loss that reads an attr-defined Partition changes with how
    the engine runs the step: the leak judgment keys on this."""

    name: str
    attr: str | None = None
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Tokens(Node):
    """All tokens of the step's batch."""
    loc: Loc = NOLOC


@dataclass(frozen=True)
class CurGroup(Node):
    """Tokens of the group bound by the enclosing Nested. Legal only under Nested."""
    loc: Loc = NOLOC


Over = Union[Tokens, CurGroup]


# --- denominators --------------------------------------------------------------


@dataclass(frozen=True)
class Count(Node):
    """The number of tokens in `over`."""

    over: Over
    loc: Loc = NOLOC


@dataclass(frozen=True)
class WSum(Node):
    """The sum of the data-supplied weights over `over`."""

    over: Over
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Const(Node):
    value: float
    loc: Loc = NOLOC


@dataclass(frozen=True)
class CountGroups(Node):
    """The number of groups of `part`."""

    part: Partition
    loc: Loc = NOLOC


Denom = Union[Count, WSum, Const, CountGroups]


# --- per-token losses ----------------------------------------------------------

PER_TOKEN_LOSS_OPS = frozenset({"ce", "logprob", "dpo", "ratio_clip"})


@dataclass(frozen=True)
class PerTokenLoss(Node):
    """The quantity computed at each token; `op` is one of PER_TOKEN_LOSS_OPS."""

    op: str
    loc: Loc = NOLOC


# --- weights -------------------------------------------------------------------


@dataclass(frozen=True)
class DataWeight(Node):
    """Data-supplied per-token weights."""
    loc: Loc = NOLOC


@dataclass(frozen=True)
class ScaledWeight(Node):
    """base / denom, denom evaluated once over its index set."""

    base: Weight
    denom: Denom
    loc: Loc = NOLOC


class GroupDenominator(StrEnum):
    """What a GroupedWeight divides by, within the token's group."""

    COUNT = "count"
    WSUM = "wsum"


@dataclass(frozen=True)
class GroupedWeight(Node):
    """base / denominator of the group of `part` that holds the token. Only a
    data-defined part reaches this form; an attr-defined part here is a leak."""

    base: Weight
    part: Partition
    denom_kind: GroupDenominator
    loc: Loc = NOLOC


Weight = Union[DataWeight, ScaledWeight, GroupedWeight]


# --- loss ----------------------------------------------------------------------


class Agg(Enum):
    SUM = "sum"
    MEAN = "mean"


@dataclass(frozen=True)
class Reduce(Node):
    """agg over the tokens of `over` of weight * of; denom is set iff agg is MEAN."""

    agg: Agg
    denom: Denom | None
    over: Over
    of: PerTokenLoss
    weight: Weight
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Nested(Node):
    """agg over the groups of `part` of an inner reduction over CurGroup."""

    agg: Agg
    part: Partition
    inner: LossExpr
    loc: Loc = NOLOC


class HoleKind(StrEnum):
    """Why a part of the program is missing."""

    UNKNOWN = "U"  # the front-end does not know the knob
    INEXPRESSIBLE = "I"  # the target surface cannot say it
    ENVIRONMENT = "ENV"  # the RL environment supplies it


@dataclass(frozen=True)
class Hole(Node):
    """A part of the program still owed; `ty` describes what would fill it."""

    kind: HoleKind
    ty: str = ""
    loc: Loc = NOLOC


LossExpr = Union[Reduce, Nested, Hole]


# --- schedules, optimizer, adapter ---------------------------------------------


@dataclass(frozen=True)
class ConstLR(Node):
    base: float
    loc: Loc = NOLOC


@dataclass(frozen=True)
class LinearLR(Node):
    """Linear decay from base to end_frac * base over the horizon."""

    base: float
    end_frac: float = 0.0
    loc: Loc = NOLOC


@dataclass(frozen=True)
class WarmupLR(Node):
    """Linear warmup over warmup_steps into `inner`."""

    warmup_steps: int
    inner: Sched
    init_frac: float = 0.0  # start of warmup as a fraction of inner's base LR
    loc: Loc = NOLOC


Sched = Union[ConstLR, LinearLR, WarmupLR]


@dataclass(frozen=True)
class AdamW(Node):
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float | None = None  # None: no clipping
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Lora(Node):
    rank: int
    alpha: float
    targets: tuple[str, ...] = ()  # empty: every linear layer
    loc: Loc = NOLOC


# --- dataset -------------------------------------------------------------------


@dataclass(frozen=True)
class HubSource(Node):
    """A Hugging Face dataset: its path, its config name and one split. When a
    local directory written by save_to_disk has that path, the loader reads
    the directory; the term does not say which was read."""

    path: str
    name: str | None = None  # the config name; None: the dataset's default config
    split: str = "train"
    loc: Loc = NOLOC


@dataclass(frozen=True)
class FileSource(Node):
    """One local data file, all of its rows."""

    path: str
    loc: Loc = NOLOC


class HoldoutPart(StrEnum):
    TRAIN = "train"
    HELD_OUT = "held_out"


@dataclass(frozen=True)
class Holdout(Node):
    """One side of a split of `inner`: the rows are permuted with `seed`, the
    first `size` are the held-out part and the rest the training part. `size`
    is a row count (int) or a fraction of the rows (float below 1), as the
    source wrote it."""

    size: int | float
    seed: int
    part: HoldoutPart
    inner: DatasetExpr
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Take(Node):
    """The first `rows` rows of `inner`, in its order; all of them when it has fewer."""

    rows: int
    inner: DatasetExpr
    loc: Loc = NOLOC


@dataclass(frozen=True)
class MessagesColumn(Node):
    """The row holds its conversation in one column. With tools_column, a row
    that has that column also carries its tool definitions there, and the
    renderer is given them."""

    column: str = "messages"
    tools_column: str | None = None
    loc: Loc = NOLOC


@dataclass(frozen=True)
class PromptResponse(Node):
    """Two turns: user = row[input_field], assistant = row[output_field]. With
    messages_column_wins, rows that have a `messages` column use that column
    and neither field is read."""

    input_field: str
    output_field: str
    messages_column_wins: bool
    loc: Loc = NOLOC


@dataclass(frozen=True)
class NamedMapping(Node):
    """A mapping fixed in a framework's code. Equal names are equal mappings."""

    name: str
    loc: Loc = NOLOC


RowMapping = Union[MessagesColumn, PromptResponse, NamedMapping]


@dataclass(frozen=True)
class Conversations(Node):
    """The rows of `inner`, each turned into a conversation by `mapping`."""

    mapping: RowMapping
    inner: DatasetExpr
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Render(Node):
    renderer: str
    inner: DatasetExpr
    train_on: str = "assistant"  # loss-mask rule: a role name, "final" or "all"
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Tokenize(Node):
    tokenizer: str
    inner: DatasetExpr
    add_bos: bool = True
    add_eos: bool = True
    loc: Loc = NOLOC


class OverlengthPolicy(StrEnum):
    """What happens to a sample longer than Truncate.max_len. The two give
    different programs on over-length data."""

    TRUNCATE = "truncate"  # cut to max_len
    MASK_OUT = "mask_out"  # stub the sample and drop it from the loss; it keeps its batch slot


@dataclass(frozen=True)
class Truncate(Node):
    max_len: int
    inner: DatasetExpr
    policy: OverlengthPolicy = OverlengthPolicy.TRUNCATE
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Batches(Node):
    """`inner` cut into batches, for `epochs` passes. A training dataset has
    this node on top; an evaluation dataset is rows and has none."""

    batch_size: int
    epochs: int
    seed: int | None  # None: no shuffle
    inner: DatasetExpr
    loc: Loc = NOLOC


DatasetExpr = Union[HubSource, FileSource, Holdout, Take, Conversations, Render, Tokenize, Truncate, Batches, Hole]


# --- program -------------------------------------------------------------------


class Publish(StrEnum):
    """When the trained weights reach the sampler."""

    NONE = "none"
    ON_OPTIM_STEP = "on_optim_step"


@dataclass(frozen=True)
class Checkpoints(Node):
    """The steps at which the run evaluates, saves and publishes. The run
    scores the evaluation dataset after every eval_every-th step (None: at no
    step), before the first step with eval_at_start, and after the last step
    with eval_at_end."""

    eval_every: int | None = None
    eval_at_start: bool = False
    eval_at_end: bool = False
    save_every: int | None = None
    publish: Publish = Publish.NONE
    loc: Loc = NOLOC


@dataclass(frozen=True)
class Program(Node):
    model_ref: str
    adapter: Lora | None  # None: full fine-tuning
    train_dataset: DatasetExpr
    loss: LossExpr
    opt: AdamW
    lr: Sched
    horizon: int | None  # optimizer steps; None: unbounded
    checkpoints: Checkpoints
    eval_dataset: DatasetExpr | None = None  # rows, with no Batches; None: the run scores no evaluation set
    loc: Loc = NOLOC


# --- judgments -----------------------------------------------------------------


def well_formedness_errors(node: Node) -> list[str]:
    """Every structural error in the term; [] means it is well formed."""
    errors: list[str] = []

    def visit(current: Node, in_nested: bool):
        if isinstance(current, CurGroup) and not in_nested:
            errors.append("CurGroup outside Nested")
        if isinstance(current, Reduce):
            if current.agg is Agg.MEAN and current.denom is None:
                errors.append("MEAN Reduce without denominator")
            if current.agg is Agg.SUM and current.denom is not None:
                errors.append("SUM Reduce with denominator")
        if isinstance(current, PerTokenLoss) and current.op not in PER_TOKEN_LOSS_OPS:
            errors.append(f"unregistered per-token op: {current.op}")
        if isinstance(current, Hole) and current.kind not in list(HoleKind):
            errors.append(f"bad hole kind: {current.kind}")
        entered = in_nested or isinstance(current, Nested)
        for child in current.children():
            visit(child, entered)

    visit(node, False)
    return errors


def leaks(node: Node) -> frozenset[str]:
    """The execution attributes whose partitions occur in the term."""
    return frozenset(
        found.attr for found in walk(node) if isinstance(found, Partition) and found.attr is not None
    )


def holes(node: Node) -> tuple[Hole, ...]:
    return tuple(found for found in walk(node) if isinstance(found, Hole))


def free_attrs(node: Node) -> frozenset[str]:
    """The execution attributes the term reads. Today they enter only through partitions."""
    return leaks(node)


__all__ = [
    "AdamW",
    "Agg",
    "Batches",
    "Checkpoints",
    "Const",
    "ConstLR",
    "Conversations",
    "Count",
    "CountGroups",
    "CurGroup",
    "DataWeight",
    "DatasetExpr",
    "FileSource",
    "GroupDenominator",
    "GroupedWeight",
    "Holdout",
    "HoldoutPart",
    "Hole",
    "HoleKind",
    "HubSource",
    "LinearLR",
    "Loc",
    "Lora",
    "LossExpr",
    "MessagesColumn",
    "NOLOC",
    "NamedMapping",
    "Nested",
    "Node",
    "OverlengthPolicy",
    "Partition",
    "PerTokenLoss",
    "Program",
    "PromptResponse",
    "Publish",
    "Reduce",
    "Render",
    "RowMapping",
    "ScaledWeight",
    "Sched",
    "Take",
    "Tokenize",
    "Tokens",
    "Truncate",
    "WSum",
    "WarmupLR",
    "Weight",
    "free_attrs",
    "holes",
    "leaks",
    "replace",
    "walk",
    "well_formedness_errors",
]
