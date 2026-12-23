"""A sampler whose vLLM does not stop: SamplerGroup with a stand-in for its actor."""
import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("ray")
from ray.exceptions import RayTaskError

from tinkercloud.training.backends.automodel import sampler
from tinkercloud.training.backends.base import BackendError

STUCK = RayTaskError("stop", "traceback", RuntimeError("process group 7 still runs"))


def _raises(error):
    async def call(*_args):
        raise error
    return SimpleNamespace(remote=call)


@pytest.fixture
def freed(monkeypatch):
    """The actors killed and the bundles removed, in order."""
    freed = []
    monkeypatch.setattr(sampler.ray, "kill", lambda host, no_restart: freed.append(host))
    monkeypatch.setattr(sampler, "remove_placement_group", freed.append)
    return freed


def test_a_vllm_that_does_not_stop_is_logged_and_the_rest_is_freed(freed, caplog):
    """Catches a teardown that ends at the error: the bundle stays reserved, and a delete stops with the model half gone."""
    group = sampler.SamplerGroup("k")
    group.host = host = SimpleNamespace(stop=_raises(STUCK))
    group.pg = "bundle"
    asyncio.run(group.stop())
    assert "process group 7 still runs" in caplog.text
    assert freed == [host, "bundle"] and group.host is None and group.pg is None


def test_a_failed_boot_names_its_own_cause_when_vllm_does_not_stop_either(freed, monkeypatch):
    """Catches the stop's error in place of the boot's, whose log tail says why vLLM did not come up."""
    host = SimpleNamespace(start=_raises(RayTaskError("start", "traceback", RuntimeError("no /health; log tail"))), stop=_raises(STUCK))
    actor_class = SimpleNamespace(options=lambda **_kw: SimpleNamespace(remote=lambda: host))
    monkeypatch.setattr(sampler, "placement_group", lambda *_a, **_kw: SimpleNamespace(ready=lambda: "ready"))
    monkeypatch.setattr(sampler.ray, "wait", lambda refs, timeout: (refs, []))
    monkeypatch.setattr(sampler.ray, "remote", lambda **_kw: lambda _cls: actor_class)
    monkeypatch.setattr(sampler, "PlacementGroupSchedulingStrategy", lambda *_a, **_kw: None)
    config = SimpleNamespace(max_loras=1, max_cpu_loras=1)
    with pytest.raises(BackendError, match="no /health; log tail"):
        asyncio.run(sampler.SamplerGroup("k").start("m", 8, 8, config))
    assert len(freed) == 2
