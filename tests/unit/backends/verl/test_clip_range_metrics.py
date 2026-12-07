"""A verl cispo pass reports the clip range it trained with; the losses this backend runs with no clip
report none. The workers are the stand-ins of `test_sampler_sleep.py`."""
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


@pytest.mark.parametrize("loss_fn_config, reported", [
    (None, (0.0, 4.0)),
    ({"clip_low_threshold": 0.5, "clip_high_threshold": 2.0}, (0.5, 2.0)),
], ids=["default", "client"])
def test_a_cispo_pass_reports_its_clip_range(backend, events, loss_fn_config, reported):
    """verl's cispo result held no clip keys, so a client could not read the range a verl pass used."""
    result = asyncio.run(backend.forward_backward(_model("a", events), [], "cispo", loss_fn_config))
    assert clip_keys(result) == {"clip_low_threshold:unique": reported[0], "clip_high_threshold:unique": reported[1]}


@pytest.mark.parametrize("loss_fn", ["ppo", "importance_sampling", "cross_entropy"])
def test_a_pass_this_backend_does_not_clip_reports_no_range(backend, events, loss_fn):
    """verl runs ppo as importance_sampling, with no clip: a range in its result would name a clip that
    never ran."""
    result = asyncio.run(backend.forward_backward(_model("a", events), [], loss_fn))
    assert clip_keys(result) == {}
