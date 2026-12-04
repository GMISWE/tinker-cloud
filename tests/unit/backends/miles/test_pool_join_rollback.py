"""A pool join that fails is rolled back on a best-effort basis: the rollback failing for a Ray or a pool
reason is logged and the join's own error is raised, while a bug in the rollback surfaces."""
import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from ray.exceptions import RayActorError

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.miles.backend import MilesBackend, MilesPool

JOIN_FAILED = RayActorError()


@pytest.fixture(autouse=True)
def miles_package(monkeypatch):
    """The miles package is not installed on CPU CI: _join_pool only needs the adapter config class."""
    module = types.ModuleType("miles.utils.adapter_config")
    module.TinkerAdapterConfig = lambda **fields: SimpleNamespace(**fields)
    for name, mod in (("miles", types.ModuleType("miles")), ("miles.utils", types.ModuleType("miles.utils")),
                      ("miles.utils.adapter_config", module)):
        monkeypatch.setitem(sys.modules, name, mod)


class Pool:
    """A pool whose first barrier (the join's load) fails and whose second (the rollback) runs `_rollback`."""

    def __init__(self, deregister_error=None, barrier_error=None):
        self.controller = SimpleNamespace(
            register_adapter=SimpleNamespace(remote=AsyncMock(return_value={"slot": 3})),
            deregister_adapter=SimpleNamespace(remote=AsyncMock(side_effect=deregister_error)),
        )
        self.train_group = SimpleNamespace(reconcile_adapters=AsyncMock(), update_weights=AsyncMock())
        self.barriers = 0

        async def submit_barrier(fn, key=None):
            self.barriers += 1
            if self.barriers == 1:
                raise JOIN_FAILED
            if barrier_error is not None:
                raise barrier_error
            return await fn()

        self.scheduler = SimpleNamespace(submit_barrier=submit_barrier)
        self.pool = MilesPool(train_group=self.train_group, rollout_manager=None, placement_group=None,
                              controller=self.controller, args=None, hf_path="fake", base_model="base")
        self.pool.scheduler = self.scheduler


def _join(fake, native_root):
    return asyncio.run(MilesBackend()._join_pool(
        fake.pool, "m", "req", "base", {"rank": 8, "alpha": 16}, False, None, native_root))


def test_a_failed_join_is_rolled_back_and_raises_its_own_error(tmp_path):
    fake = Pool()
    with pytest.raises(BackendError) as raised:
        _join(fake, tmp_path)
    assert raised.value.original_error is JOIN_FAILED
    fake.controller.deregister_adapter.remote.assert_awaited_once_with("m")
    fake.train_group.reconcile_adapters.assert_awaited()
    assert "m" not in fake.pool.tenants


@pytest.mark.parametrize("fake", [
    Pool(deregister_error=RayActorError()),
    Pool(barrier_error=BackendError("scheduler closed", backend="miles", operation="barrier")),
], ids=["ray_refused_the_rollback", "pool_closed_before_the_rollback"])
def test_a_rollback_that_cannot_run_is_logged_and_the_join_error_is_raised(fake, caplog, tmp_path):
    with pytest.raises(BackendError) as raised:
        _join(fake, tmp_path)
    assert raised.value.original_error is JOIN_FAILED
    assert "Pool join rollback failed" in caplog.text


def test_a_bug_in_the_rollback_surfaces(tmp_path):
    with pytest.raises(RuntimeError, match="rollback bug"):
        _join(Pool(deregister_error=RuntimeError("rollback bug")), tmp_path)
