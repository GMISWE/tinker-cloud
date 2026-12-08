"""A verl cispo or ppo pass reports the clip range it trained with; the losses this backend runs with no
clip report none. The workers are the stand-ins of `test_sampler_sleep.py`."""
import asyncio

import pytest

pytest.importorskip("verl", reason="the backend module imports verl's types")

from . import test_sampler_sleep
from .test_sampler_sleep import _model

# that suite's fixtures: the list the stand-ins record in, and the backend around them
events = test_sampler_sleep.events
backend = test_sampler_sleep.backend


def clip_keys(result):
    return {k: v for k, v in result["metrics"].items() if k.startswith("clip_")}


@pytest.mark.parametrize("loss_fn, loss_fn_config, reported", [
    ("cispo", None, (0.0, 4.0)),
    ("cispo", {"clip_low_threshold": 0.5, "clip_high_threshold": 2.0}, (0.5, 2.0)),
    ("ppo", None, (0.8, 1.2)),
    ("ppo", {"clip_low_threshold": 0.5, "clip_high_threshold": 2.0}, (0.5, 2.0)),
], ids=["cispo-default", "cispo-client", "ppo-default", "ppo-client"])
def test_a_clipped_pass_reports_its_clip_range(backend, events, loss_fn, loss_fn_config, reported):
    """A clipped verl result held no clip keys, so a client could not read the range a verl pass used:
    cispo's before it reported one, ppo's while it ran unclipped."""
    result = asyncio.run(backend.forward_backward(_model("a", events), [], loss_fn, loss_fn_config))
    assert clip_keys(result) == {"clip_low_threshold:unique": reported[0], "clip_high_threshold:unique": reported[1]}


@pytest.mark.parametrize("loss_fn", ["importance_sampling", "cross_entropy"])
def test_a_pass_this_backend_does_not_clip_reports_no_range(backend, events, loss_fn):
    """A range in the result of an unclipped loss would name a clip that never ran."""
    result = asyncio.run(backend.forward_backward(_model("a", events), [], loss_fn))
    assert clip_keys(result) == {}
