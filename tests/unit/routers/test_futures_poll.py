"""retrieve_future long-polls on the operation's task and then answers from storage."""
import asyncio
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tinkercloud.training.config import AuthConfig
from tinkercloud.training.core.runtime_state import TrainingRuntimeState
from tinkercloud.training.routers import futures
from tinkercloud.training.storage.futures import FuturesStorage
from tinkercloud.training.storage.sample_futures import SampleFutureStore
from tinkercloud.training.utils.auth import APIKeyAuth


@pytest.fixture
def client(tmp_path):
    store = FuturesStorage(tmp_path / "futures.db")
    app = FastAPI()
    app.include_router(futures.router)
    app.state.futures_storage = store
    app.state.sample_futures = SampleFutureStore()
    app.state.runtime = TrainingRuntimeState()
    app.state.auth = APIKeyAuth(AuthConfig(api_key="test-key"))
    try:
        with TestClient(app, headers={"X-API-Key": "test-key"}) as c:
            yield c, store
    finally:
        store.close()


def serve_task(monkeypatch, coroutine_factory):
    """Make TaskManager.get_task return a task of the route's own event loop, and keep it for the test."""
    made = []

    def get_task(request_id):
        task = asyncio.get_running_loop().create_task(coroutine_factory())
        made.append(task)
        return task

    monkeypatch.setattr(futures.TaskManager, "get_task", staticmethod(get_task))
    return made


def poll(c):
    return c.post("/api/v1/retrieve_future", json={"request_id": "r1"})


def test_a_task_that_raises_leaves_the_poll_a_408_from_storage(client, monkeypatch):
    """Catches a poll that lets the task's own error out: an error raised while the failure was being recorded
    would answer 500, and the SDK retries a 500 as it retries the 408 the future still deserves."""
    c, store = client
    store.save_future("r1", "optim_step", {}, model_id="m", seq_id=1)

    async def raises():
        raise RuntimeError("the failure could not be recorded")

    serve_task(monkeypatch, raises)
    response = poll(c)
    assert response.status_code == 408
    assert store.get_future("r1")["status"] == "pending"


def test_a_task_that_recorded_its_failure_is_answered_with_it(client, monkeypatch):
    """Catches a poll that answers before re-reading storage: the recorded failure must reach the client as a 400."""
    c, store = client
    store.save_future("r1", "optim_step", {}, model_id="m", seq_id=1)

    async def fails_after_recording():
        store.update_status("r1", "failed", {"error": "optimizer diverged"})
        raise RuntimeError("after recording")

    serve_task(monkeypatch, fails_after_recording)
    response = poll(c)
    assert response.status_code == 400
    assert "optimizer diverged" in response.text


def test_a_task_that_finishes_answers_at_once_not_after_the_hold(client, monkeypatch):
    """Catches a wait that always sits out the hold: a result ready in milliseconds would take LONG_POLL_HOLD_S."""
    c, store = client
    monkeypatch.setattr(futures, "LONG_POLL_HOLD_S", 20.0)
    store.save_future("r1", "optim_step", {}, model_id="m", seq_id=1)

    async def completes():
        await asyncio.sleep(0.05)
        store.update_status("r1", "completed", {"metrics": {"loss": 1.0}})

    serve_task(monkeypatch, completes)
    started = time.monotonic()
    response = poll(c)
    assert response.status_code == 200 and response.json() == {"metrics": {"loss": 1.0}}
    assert time.monotonic() - started < 5.0


def test_the_hold_ending_answers_408_and_leaves_the_task_running(client, monkeypatch):
    """Catches a wait that cancels the task when the hold ends: the operation would die with the poll, not finish."""
    c, store = client
    monkeypatch.setattr(futures, "LONG_POLL_HOLD_S", 0.2)
    store.save_future("r1", "optim_step", {}, model_id="m", seq_id=1)

    async def runs_long():
        await asyncio.sleep(30)

    made = serve_task(monkeypatch, runs_long)
    response = poll(c)
    assert response.status_code == 408
    assert not made[0].cancelled() and not made[0].done()
