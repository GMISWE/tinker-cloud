"""A cispo forward_backward reports the clip range it trained with; the nemo_rl backend reports it
at its optimizer step, where its buffered pass runs.

The workers are the stand-ins of `test_sampler_sleep.py`."""
import asyncio

import pytest

pytest.importorskip("verl", reason="the backend module imports verl's types")

from . import test_sampler_sleep
from .test_sampler_sleep import _model

# that suite's fixtures: the list the stand-ins record in, and the backend around them
events = test_sampler_sleep.events
backend = test_sampler_sleep.backend


@pytest.mark.parametrize("loss_fn_config, reported", [
    ({}, (0.0, 4.0)),
    ({"clip_low_threshold": 0.5, "clip_high_threshold": 2.0}, (0.5, 2.0)),
], ids=["default", "client"])
def test_a_cispo_pass_reports_its_clip_range(backend, events, loss_fn_config, reported):
    """verl's cispo result had no clip keys, so a client could not read the range a verl pass used."""
    result = asyncio.run(backend.forward_backward(_model("a", events), [], "cispo", loss_fn_config))
    assert (result["metrics"]["clip_low_threshold"], result["metrics"]["clip_high_threshold"]) == reported
