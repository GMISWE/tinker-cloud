"""A failed model's training run is marked `corrupted` by whatever first answers for the failure."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tinkercloud_state_client import StateRefused, StateUnavailable

from tinkercloud.training.core.sample_tasks import start_sample_task
from tinkercloud.training.core.task_manager import TaskManager
from tinkercloud.training.storage.futures import FuturesStorage
from tinkercloud.training.storage.sample_futures import SampleFutureStore


def _failed_clients():
    return {"m": {"backend_handle": SimpleNamespace(failure="the engine died")}}


def test_a_sample_that_finds_its_model_failed_marks_the_run():
    """A sample may be the first request to meet a failure (a dead engine): catches a mark written for
    training requests only."""
    records = SimpleNamespace(update_run=AsyncMock())

    async def scenario():
        store = SampleFutureStore()
        store.register("r", "asample", "m", "s", None, {})

        async def sample():
            raise RuntimeError("engine gone")

        await start_sample_task(store, _failed_clients(), records, "r", "asample", sample)

    asyncio.run(scenario())
    records.update_run.assert_awaited_once_with("m", {"corrupted": True})


@pytest.mark.parametrize("error", [StateUnavailable("no answer"), StateRefused("OOM")])
def test_a_failed_request_is_answered_when_the_run_cannot_be_written(tmp_path, error):
    """Catches a state server error that escapes the failure handler and leaves the future pending."""
    storage = FuturesStorage(tmp_path / "futures.db")
    records = SimpleNamespace(update_run=AsyncMock(side_effect=error))

    async def scenario():
        async def step():
            raise RuntimeError("step failed")

        manager = TaskManager(storage, _failed_clients(), records)
        manager.create_task("r", "save_weights", "m", {}, step)
        await manager.wait_all()

    asyncio.run(scenario())
    records.update_run.assert_awaited_once()
    assert storage.get_future("r")["status"] == "failed"
