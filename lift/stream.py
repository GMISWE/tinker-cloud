"""The shape every emitter expects of a Program's stream: batches of truncated,
tokenized, rendered conversations of one data source, with or without rows
held out."""

from __future__ import annotations

from dataclasses import dataclass

from lift import ir


@dataclass(frozen=True)
class StreamLayers:
    """The nodes of a stream, outermost first. holdout is None when the stream
    holds no rows out."""

    batches: ir.BatchStream
    truncate: ir.Truncate
    tokenize: ir.Tokenize
    render: ir.Render
    conversations: ir.Conversations
    holdout: ir.Holdout | None
    source: ir.HubSource | ir.FileSource


def stream_layers(batches: ir.BatchStream) -> StreamLayers:
    """The layers beneath `batches`. A stream of another shape is a front-end
    bug, not a program an emitter can refuse; a stream with a hole is refused
    before this is called."""
    truncate = batches.inner
    assert isinstance(truncate, ir.Truncate)
    tokenize = truncate.inner
    assert isinstance(tokenize, ir.Tokenize)
    render = tokenize.inner
    assert isinstance(render, ir.Render)
    conversations = render.inner
    assert isinstance(conversations, ir.Conversations)
    holdout = conversations.inner if isinstance(conversations.inner, ir.Holdout) else None
    source = holdout.inner if holdout is not None else conversations.inner
    assert isinstance(source, (ir.HubSource, ir.FileSource))
    return StreamLayers(batches, truncate, tokenize, render, conversations, holdout, source)
