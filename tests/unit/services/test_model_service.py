"""ModelService.create_model: a create that fails after the backend allocated the model undoes all of it,
and a delete that arrives while the create runs is refused, not answered as an unknown model."""
import asyncio
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from tinkercloud_state_client import StateRefused, StateUnavailable

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.fake.backend import FakeBackend
from tinkercloud.training.checkpoints.store import CheckpointStore
from tinkercloud.training.core.model_state import ModelNotFound
from tinkercloud.training.models.requests import OptimizerConfig
from tinkercloud.training.services.model_service import CreateInProgress, ModelService
from tinkercloud.training.state.records import Records


class _Refusing(Records):
    """A full state server: the write of a run is refused."""

    async def save_run(self, run_id, run):
        raise StateRefused("OOM command not allowed when used memory > 'maxmemory'")


class _Unreadable(Records):
    """Every read of a record raises."""

    async def _refuse(self, *args, **kwargs):
        raise StateUnavailable("no answer")

    run = page_of_runs = entry = entries = _refuse


def _create_model(service, clients, runs):
    """create_model for model \"m\": the body of the task submit_create queues."""
    return service.create_model(
        model_id="m", request_id="r", base_model="fake/tiny", lora_config=None, parallelism_config=None,
        training_clients=clients, training_runs_metadata=runs,
        optimizer_config=OptimizerConfig(),
    )


def _submit(service, create_task, task_func):
    """submit_create for model "m" through a task manager whose create_task is `create_task`."""
    return service.submit_create(
        SimpleNamespace(create_task=create_task), request_id="r", operation="create_model", model_id="m",
        payload={}, task_func=task_func,
    )


def _scheduling(tasks):
    """A create_task that schedules `task_func` and owns the request, as TaskManager's does; the
    scheduled tasks go into `tasks`."""
    def create_task(*, request_id, task_func, **_):
        tasks.append(asyncio.create_task(task_func()))
        return request_id
    return create_task


async def _create(service, clients, runs):
    """A create of model "m" as a route makes it: create_model inside the task submit_create queues."""
    tasks = []
    _submit(service, _scheduling(tasks), lambda: _create_model(service, clients, runs))
    return await tasks[0]


def _run(service):
    return asyncio.run(service.store.record_store.run("m"))


def _backend_serving(endpoints):
    """A FakeBackend whose models claim to be served from `endpoints`."""
    class Serving(FakeBackend):
        async def create_model(self, *args, **kwargs):
            handle = await super().create_model(*args, **kwargs)
            handle.inference_endpoints = endpoints
            return handle
    return Serving()


@pytest.fixture
def make_service(tmp_path, state_server):
    def make(backend=None, records=Records):
        store = CheckpointStore(tmp_path / "ckpt", records(state_server), "e")
        return ModelService(backend=backend or FakeBackend(), store=store,
                            sample_futures=SimpleNamespace(cancel_model=lambda _model_id: 0))
    return make


class _Recording(FakeBackend):
    """A FakeBackend that keeps the num_gpus it was given."""
    given = None

    async def create_model(self, *args, **kwargs):
        self.given = kwargs["num_gpus"]
        return await super().create_model(*args, **kwargs)


def test_a_backend_that_needs_no_gpus_is_created_on_a_machine_with_none(make_service, tmp_path, no_gpu_source):
    """Catches a create that still asks detect_num_gpus() for a backend with needs_gpus False."""
    backend = _Recording()
    service, clients, runs = make_service(backend), {}, {}
    asyncio.run(_create(service, clients, runs))
    assert set(clients) == {"m"} and backend.given == 0


def test_a_backend_that_needs_gpus_is_still_refused_on_a_machine_with_none(make_service, tmp_path, no_gpu_source):
    """Catches a create that skips detection for every backend: a GPU backend would be built with num_gpus=0."""
    class NeedsGpus(_Recording):
        needs_gpus = True

    backend = NeedsGpus()
    service, clients, runs = make_service(backend), {}, {}
    with pytest.raises(RuntimeError, match="set NUM_GPUS"):
        asyncio.run(_create(service, clients, runs))
    assert backend.given is None and clients == {} and backend._models == {}


def test_gpu_detection_runs_off_the_event_loop(make_service, tmp_path, monkeypatch):
    """Catches detect_num_gpus() called on the event loop: its nvidia-smi fallback can wait out a 5 s
    timeout there, and every request the engine serves waits with it."""
    class NeedsGpus(_Recording):
        needs_gpus = True

    detected_on = []

    def detect():
        detected_on.append(threading.current_thread())
        return 2
    monkeypatch.setattr("tinkercloud.training.services.model_service.detect_num_gpus", detect)
    backend = NeedsGpus()
    service, clients, runs = make_service(backend), {}, {}
    asyncio.run(_create(service, clients, runs))   # its loop runs on this thread
    assert backend.given == 2 and len(detected_on) == 1 and detected_on[0] is not threading.current_thread()


def test_a_create_that_works_registers_the_model(make_service, tmp_path):
    service, clients, runs = make_service(), {}, {}
    asyncio.run(_create(service, clients, runs))
    assert set(clients) == {"m"} and set(runs) == {"m"} and set(service.backend._models) == {"m"}
    assert _run(service) is not None


@pytest.mark.parametrize("field", ["created_at", "last_request_time"])
def test_a_created_run_records_utc_on_a_non_utc_host(make_service, utc_run_clock, field):
    """Each field catches its own writer still using the host's local clock."""
    service, clients, runs = make_service(), {}, {}
    asyncio.run(_create(service, clients, runs))
    assert _run(service)[field] == utc_run_clock


def test_a_deleted_run_records_utc_on_a_non_utc_host(make_service, utc_run_clock):
    """Catches delete stamping local time, or leaving the create's timestamp unchanged."""
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        await _create(service, clients, runs)
        await service.store.record_store.update_run("m", {"last_request_time": "2000-01-01T00:00:00"})
        await service.delete_model("m", clients)

    asyncio.run(scenario())
    assert _run(service)["last_request_time"] == utc_run_clock


def test_the_creation_time_is_utc_and_taken_when_accepted(make_service, tmp_path, monkeypatch):
    """The gateway compares this time with its store's birth, in UTC: stamped when the create ends, a
    create that a lost store forwarded and that ends after the new store's birth reads as the new
    store's orphan and is deleted; a naive local time cannot be compared at all."""
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "m.hold").touch()
    monkeypatch.setenv("FAKE_BACKEND_GATE", str(gate))
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        tasks = []
        _submit(service, _scheduling(tasks), lambda: _create_model(service, clients, runs))
        submitted = datetime.now(timezone.utc)
        await asyncio.sleep(0.1)   # inside the backend's create, held
        (gate / "m.hold").unlink()
        await tasks[0]
        return submitted

    submitted = asyncio.run(scenario())
    created = datetime.fromisoformat(clients["m"]["created_at"])
    assert created.utcoffset() == timedelta(0) and created <= submitted


def test_a_run_record_that_cannot_be_written_releases_the_backend_model(make_service):
    service, clients, runs = make_service(records=_Refusing), {}, {}
    with pytest.raises(StateRefused):
        asyncio.run(_create(service, clients, runs))
    assert service.backend._models == {}   # it used to stay allocated, in no registry the reaper or delete_model reads
    assert clients == {} and runs == {} and _run(service) is None


def test_a_create_reads_no_training_run_record(make_service, tmp_path):
    """A read between the backend's create and the undo's `try` stranded the model when the read raised."""
    service, clients, runs = make_service(records=_Unreadable), {}, {}
    asyncio.run(_create(service, clients, runs))
    assert set(clients) == {"m"} and set(runs) == {"m"} and set(service.backend._models) == {"m"}


def test_a_route_that_is_refused_undoes_everything_the_create_recorded(make_service, tmp_path):
    """InferenceEndpoint raises ValueError for a URL that is not http(s); the route is checked before the record is saved."""
    service, clients, runs = make_service(_backend_serving(["engine:8000"])), {}, {}
    with pytest.raises(ValueError, match=r"inference endpoint must be an http\(s\) URL, got 'engine:8000'"):
        asyncio.run(_create(service, clients, runs))
    assert service.backend._models == {}
    assert clients == {} and runs == {}
    assert _run(service) is None   # list_training_runs must not list a run whose create failed
    assert asyncio.run(service.store.record_store.page_of_runs(10, 0)) == ([], 0)


def test_a_delete_while_the_create_runs_is_refused_and_the_model_is_freed_after(make_service, tmp_path, monkeypatch):
    """The gateway reads a 404 as a confirmed delete and drops the reap, so a model whose create is still
    running must not answer one: the create then ends with a live model nothing frees."""
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "m.hold").touch()
    monkeypatch.setenv("FAKE_BACKEND_GATE", str(gate))
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        tasks = []
        _submit(service, _scheduling(tasks), lambda: _create_model(service, clients, runs))
        creating, = tasks
        with pytest.raises(CreateInProgress):   # the create has not taken its first step
            await service.delete_model("m", clients)
        await asyncio.sleep(0.1)   # inside the backend's create, held
        with pytest.raises(CreateInProgress):
            await service.delete_model("m", clients)
        (gate / "m.hold").unlink()
        await creating
        await service.delete_model("m", clients)

    asyncio.run(scenario())
    assert clients == {} and service.backend._models == {}


def test_a_create_that_failed_is_an_unknown_model_to_delete(make_service, tmp_path, monkeypatch):
    """A delete is refused only while the create runs; once it failed, the model is unknown again (404)."""
    gate = tmp_path / "gate"
    gate.mkdir()
    (gate / "m.fail").touch()
    monkeypatch.setenv("FAKE_BACKEND_GATE", str(gate))
    service, clients, runs = make_service(), {}, {}
    queued = []
    _submit(service, lambda *, request_id, task_func, **_: queued.append(task_func) or request_id,
            lambda: _create_model(service, clients, runs))
    with pytest.raises(BackendError, match="failed by"):
        asyncio.run(queued[0]())
    with pytest.raises(ModelNotFound):
        asyncio.run(service.delete_model("m", clients))


def test_a_submit_that_raises_leaves_the_model_unknown_to_delete(make_service, tmp_path):
    """No task runs, so nothing would clear a mark put on before the submit: every delete of the id
    would answer 409 and the gateway would retry its reap forever."""
    service = make_service()

    def create_task(**_):
        raise sqlite3.OperationalError("database is locked")   # what saving the future can raise

    with pytest.raises(sqlite3.OperationalError):
        _submit(service, create_task, lambda: None)
    with pytest.raises(ModelNotFound):
        asyncio.run(service.delete_model("m", {}))


def test_a_resend_answered_by_an_earlier_request_adds_no_mark(make_service, tmp_path):
    """create_task answers a resent seq_id with the earlier request and runs no task; a mark added here
    would outlive that request's create, which clears only once."""
    service = make_service()
    assert _submit(service, lambda **_: "earlier", lambda: None) == "earlier"
    with pytest.raises(ModelNotFound):
        asyncio.run(service.delete_model("m", {}))


def test_a_delete_after_the_create_but_before_the_task_ends_is_refused(make_service, tmp_path):
    """A create via load loads into the model after create_model returns; a mark cleared when
    create_model returns lets a delete tear the model down under that load."""
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        created, loaded = asyncio.Event(), asyncio.Event()

        async def create_then_load():
            await _create_model(service, clients, runs)
            created.set()
            await loaded.wait()   # stands in for the load into the new model

        tasks = []
        _submit(service, _scheduling(tasks), create_then_load)
        await created.wait()
        assert "m" in clients
        with pytest.raises(CreateInProgress):
            await service.delete_model("m", clients)
        loaded.set()
        await tasks[0]
        await service.delete_model("m", clients)

    asyncio.run(scenario())
    assert clients == {} and service.backend._models == {}


def test_a_failed_release_does_not_hide_the_create_error(make_service, tmp_path, monkeypatch):
    async def broken(self, handle):
        raise RuntimeError("engine gone")

    monkeypatch.setattr(FakeBackend, "delete_model", broken)
    with pytest.raises(StateRefused):
        asyncio.run(_create(make_service(records=_Refusing), {}, {}))


def test_deleting_a_failed_model_marks_its_run_corrupted(make_service):
    """Catches a model that failed between requests (nemo_rl, a dead engine) and is deleted with its run still OK."""
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        await _create(service, clients, runs)
        clients["m"]["backend_handle"].failure = "the engine died"
        await service.delete_model("m", clients)
        return await service.store.record_store.run("m")

    assert asyncio.run(scenario())["corrupted"] is True


@pytest.mark.parametrize("answers", [True, False])
def test_a_delete_ends_whether_or_not_the_records_can_be_written(make_service, monkeypatch, answers):
    service, clients, runs = make_service(), {}, {}

    async def scenario():
        await _create(service, clients, runs)
        records = service.store.record_store
        await records.update_run("m", {"last_request_time": "2000-01-01T00:00:00"})
        with monkeypatch.context() as m:
            if not answers:
                m.setattr(records, "entries", _Unreadable._refuse.__get__(records))
            assert (await service.delete_model("m", clients))["model_id"] == "m"
        assert clients == {} and service.backend._models == {}
        # catches a delete that writes nothing: the create had written the field already
        assert ((await records.run("m"))["last_request_time"] != "2000-01-01T00:00:00") == answers

    asyncio.run(scenario())
