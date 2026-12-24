"""A create whose run record gets no answer leaves no model and no listed run."""
import asyncio
from types import SimpleNamespace

import pytest
from tinkercloud_state_client import StateUnavailable

from tinkercloud.training.backends.fake.backend import FakeBackend
from tinkercloud.training.checkpoints.store import CheckpointStore
from tinkercloud.training.models.requests import OptimizerConfig
from tinkercloud.training.services.model_service import ModelService
from tinkercloud.training.state.records import Records


class _LostAnswer(Records):
    """The state server carries out the write of a run, and its answer never arrives; it then answers no call until
    `down` more have failed."""
    down = 0

    async def save_run(self, run_id, run):
        await super().save_run(run_id, run)
        raise StateUnavailable("no answer")

    async def delete_run(self, run):
        if self.down:
            self.down -= 1
            raise StateUnavailable("no answer")
        await super().delete_run(run)


@pytest.mark.parametrize("down", [0, 1, 3])
def test_a_create_whose_record_gets_no_answer_is_undone_once_the_server_answers(tmp_path, state_server, monkeypatch, down):
    monkeypatch.setattr("tinkercloud.training.checkpoints.store.REMOVE_AFTER_S", 0.01)
    records = _LostAnswer(state_server)
    records.down = down
    service = ModelService(backend=FakeBackend(), store=CheckpointStore(tmp_path, records, "e"),
                           sample_futures=SimpleNamespace())
    clients, runs = {}, {}

    async def scenario():
        upkeep = asyncio.create_task(service.store.sweep_forever())
        tasks = []

        def create_task(*, request_id, task_func, **_):
            tasks.append(asyncio.create_task(task_func()))
            return request_id
        service.submit_create(
            SimpleNamespace(create_task=create_task), request_id="r", operation="create_model", model_id="m", payload={},
            task_func=lambda: service.create_model(
                model_id="m", request_id="r", base_model="fake/tiny", lora_config=None, parallelism_config=None,
                training_clients=clients, training_runs_metadata=runs, optimizer_config=OptimizerConfig()))
        with pytest.raises(StateUnavailable):
            await tasks[0]
        assert service.backend._models == {} and clients == {} and runs == {}
        for _ in range(100):
            if await records.run("m") is None:
                break
            await asyncio.sleep(0.02)
        assert await records.run("m") is None and await records.page_of_runs(10, 0) == ([], 0)
        upkeep.cancel()
    asyncio.run(scenario())
