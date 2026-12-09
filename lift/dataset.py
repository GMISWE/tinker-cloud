"""The shape every emitter expects of a dataset in a Program: truncated,
tokenized, rendered conversations of one data source, with or without rows
held out and with or without a cap on the rows. A training dataset is batches
of them; an evaluation dataset is the rows alone."""

from __future__ import annotations

from dataclasses import dataclass, replace

from lift import ir


@dataclass(frozen=True)
class DatasetLayers:
    """The nodes of a dataset beneath its Batches, outermost first. take is
    None when every row is read, holdout when no rows are held out."""

    truncate: ir.Truncate
    tokenize: ir.Tokenize
    render: ir.Render
    conversations: ir.Conversations
    take: ir.Take | None
    holdout: ir.Holdout | None
    source: ir.HubSource | ir.FileSource


def _row_layers(dataset: ir.DatasetExpr) -> tuple[ir.Truncate, ir.Tokenize, ir.Render]:
    """The three layers over the conversations of a training dataset (beneath
    its Batches) or of an evaluation dataset. A dataset of another shape is a
    front-end bug, not a program an emitter can refuse."""
    truncate = dataset.inner if isinstance(dataset, ir.Batches) else dataset
    assert isinstance(truncate, ir.Truncate)
    tokenize = truncate.inner
    assert isinstance(tokenize, ir.Tokenize)
    render = tokenize.inner
    assert isinstance(render, ir.Render)
    return truncate, tokenize, render


def dataset_layers(dataset: ir.DatasetExpr) -> DatasetLayers:
    """The layers of a training or an evaluation dataset. A dataset with a
    hole is refused before this is called."""
    truncate, tokenize, render = _row_layers(dataset)
    conversations = render.inner
    assert isinstance(conversations, ir.Conversations)
    take = conversations.inner if isinstance(conversations.inner, ir.Take) else None
    capped = take.inner if take is not None else conversations.inner
    holdout = capped if isinstance(capped, ir.Holdout) else None
    source = holdout.inner if holdout is not None else capped
    assert isinstance(source, (ir.HubSource, ir.FileSource))
    return DatasetLayers(truncate, tokenize, render, conversations, take, holdout, source)


def with_conversations(dataset: ir.DatasetExpr, conversations: ir.DatasetExpr) -> ir.Truncate:
    """The rows `dataset` would give if it rendered, tokenized and truncated
    `conversations`: an evaluation dataset that differs from it in its rows alone."""
    truncate, tokenize, render = _row_layers(dataset)
    return replace(truncate, inner=replace(tokenize, inner=replace(render, inner=conversations)))
