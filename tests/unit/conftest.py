import hmac
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


# the directories and files of tests/unit whose tests start server processes
START_SERVERS = {"engine", "gateway", "test_env_config.py", "test_rotate_readiness_marker.py",
                 "test_single_process_stop.py", "test_state.py"}


@pytest.fixture(autouse=True)
def state_server_where_servers_start(request):
    """The other tests also run where state_server.sh cannot: on Linux arm64, or without a network."""
    if request.path.relative_to(Path(__file__).parent).parts[0] in START_SERVERS:
        request.getfixturevalue("state_server")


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
