"""The shape every emitter expects of a Program's stream: batches of truncated,
tokenized, rendered samples of one data source."""

from __future__ import annotations

from dataclasses import dataclass

from lift import ir


@dataclass(frozen=True)
class StreamLayers:
    """The five nodes of a stream, outermost first."""

    batches: ir.BatchStream
    truncate: ir.Truncate
    tokenize: ir.Tokenize
    render: ir.Render
    source: ir.DataSource


def stream_layers(batches: ir.BatchStream) -> StreamLayers:
    """The layers beneath `batches`. A stream of another shape is a front-end
    bug, not a program an emitter can refuse."""
    truncate = batches.inner
    assert isinstance(truncate, ir.Truncate)
    tokenize = truncate.inner
    assert isinstance(tokenize, ir.Tokenize)
    render = tokenize.inner
    assert isinstance(render, ir.Render)
    source = render.inner
    assert isinstance(source, ir.DataSource)
    return StreamLayers(batches, truncate, tokenize, render, source)
