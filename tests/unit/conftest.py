import asyncio
import hmac
import inspect
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


# the directories and files of tests/unit whose tests start server processes
START_SERVERS = {"engine", "gateway", "test_env_config.py", "test_rotate_readiness_marker.py",
                 "test_shutdown_limit.py", "test_single_process_stop.py", "test_state.py",
                 "checkpoints", "routers", "services", "state"}


@pytest.fixture(autouse=True)
def state_server_where_servers_start(request, monkeypatch):
    """The other tests also run where state_server.sh cannot: on Linux arm64, or without a network. They do not see the
    address of one an earlier test started: a file missing from START_SERVERS would pass in the suite and fail alone."""
    if request.path.relative_to(Path(__file__).parent).parts[0] in START_SERVERS:
        url = request.getfixturevalue("state_server")
        asyncio.run(raw_command(url, b"FLUSHALL"))   # tests use the same ids
    elif "state_server" not in request.fixturenames:
        monkeypatch.delenv("TINKERCLOUD_STATE_URL", raising=False)


@pytest.fixture(scope="session")
def state_server():
    """One state server for the suite, named in the environment every test's server process inherits."""
    script = str(Path(__file__).resolve().parents[2] / "scripts/lib/state_server.sh")
    directory = tempfile.mkdtemp(prefix="tcstate", dir="/tmp")   # a unix socket's path is short
    url = subprocess.run([script, "start", directory], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TINKERCLOUD_STATE_URL", url)
        yield url
    subprocess.run([script, "stop", directory], check=True)
    shutil.rmtree(directory)


@pytest.fixture
def records(state_server):
    """The suite's state server, emptied, through the records' own interface."""
    from tinkercloud.training.state.records import Records
    found = Records(state_server)
    asyncio.run(raw_command(state_server, b"FLUSHALL"))
    return found


async def raw_command(state_url, *args):
    from tinkercloud_state_client import StateClient
    return await StateClient(state_url).execute_command(*args)


class SyncStore:
    """The store, each coroutine run to its end."""

    def __init__(self, store):
        self.real = store

    def __getattr__(self, name):
        found = getattr(self.real, name)
        if not inspect.iscoroutinefunction(found):
            return found
        return lambda *a, **k: asyncio.run(found(*a, **k))

    def require(self, ref, kind=None):
        return self.real.root(asyncio.run(self.real.require(ref, kind)))

    def resolve_resume(self, ref, optimizer):
        return self.real.root(asyncio.run(self.real.resolve_resume(ref, optimizer)))

    def next_step(self, model_id):
        return asyncio.run(self.real.record_store.next_step(model_id))

    def key_count(self):
        return asyncio.run(self.real.record_store._state.command(b"DBSIZE"))

    def save_run(self, run_id, run):
        asyncio.run(self.real.record_store.save_run(run_id, {"created_at": "2026-01-01T00:00:00", **run}))


def restarted(store):
    """The store of a new process over the same directory and records."""
    from tinkercloud.training.checkpoints.store import CheckpointStore
    return SyncStore(CheckpointStore(store.base, store.record_store, store.engine))


@pytest.fixture
def store(tmp_path, records):
    from tinkercloud.training.checkpoints.store import CheckpointStore
    return SyncStore(CheckpointStore(tmp_path / "ckpt", records, "e"))


@pytest.fixture
def own_state_server(tmp_path_factory):
    """A state server of the test's own, to stop or fill: (URL, stop, start)."""
    script = str(Path(__file__).resolve().parents[2] / "scripts/lib/state_server.sh")
    directory = tempfile.mkdtemp(prefix="tcown", dir="/tmp")

    def start():
        return subprocess.run([script, "start", directory], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()

    def stop():
        subprocess.run([script, "stop", directory], check=True)
    yield start(), stop, start
    stop()
    shutil.rmtree(directory)


@pytest.fixture
def no_gpu_source(monkeypatch):
    """A machine detect_num_gpus() has nothing to read on: no env var, no Ray cluster, no nvidia-smi."""
    monkeypatch.delenv("NUM_GPUS", raising=False)
    monkeypatch.delenv("SLIME_NUM_GPUS", raising=False)
    import ray
    monkeypatch.setattr(ray, "is_initialized", lambda: False)

    def no_binary(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(subprocess, "run", no_binary)


@pytest.fixture
def compared_keys(monkeypatch):
    """The second argument of every hmac.compare_digest call, in call order; the real comparison still runs."""
    compared = []
    real = hmac.compare_digest
    monkeypatch.setattr(hmac, "compare_digest", lambda a, b: compared.append(b) or real(a, b))
    return compared
