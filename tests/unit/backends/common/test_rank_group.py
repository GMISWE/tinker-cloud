"""placed_bundles: bundles that are not placed in time fail the create and leave no placement group."""
import asyncio
import types

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.common import rank_group


def test_bundles_not_placed_in_time_are_removed_and_named(monkeypatch):
    """Catches a pending placement group left behind: it would take the next GPUs that come free."""
    removed = []
    pg = types.SimpleNamespace(ready=lambda: "ready-ref")
    monkeypatch.setattr(rank_group, "placement_group", lambda bundles, strategy, name: pg)
    monkeypatch.setattr(rank_group, "remove_placement_group", removed.append)
    monkeypatch.setattr(rank_group.ray, "wait", lambda refs, timeout: ([], refs))
    with pytest.raises(BackendError, match=r"\[b\] create_model: 4 free GPUs for model m were not placed within 60s"):
        asyncio.run(rank_group.placed_bundles("tt-m", 4, "model m", "b"))
    assert removed == [pg]


def test_placed_bundles_are_returned(monkeypatch):
    """Catches a group whose bundles are not one GPU each, or not packed on one node."""
    seen = {}
    pg = types.SimpleNamespace(ready=lambda: "ready-ref")

    def place(bundles, strategy, name):
        seen.update(bundles=bundles, strategy=strategy, name=name)
        return pg

    monkeypatch.setattr(rank_group, "placement_group", place)
    monkeypatch.setattr(rank_group.ray, "wait", lambda refs, timeout: (refs, []))
    assert asyncio.run(rank_group.placed_bundles("tt-m", 2, "model m", "b")) is pg
    assert seen == {"bundles": [{"GPU": 1, "CPU": 1}] * 2, "strategy": "PACK", "name": "tt-m"}
