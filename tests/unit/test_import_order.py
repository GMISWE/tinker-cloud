"""The checkpoints, storage, models and proto packages import each other one way: each can be the first
import of a process. A backend's worker imports them without the state client."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("package", ["checkpoints.store", "storage", "models", "proto"])
def test_the_package_is_the_first_import_of_a_process(package):
    """The storage package imported the models, which import the checkpoints, which import the
    storage: a process that imported the checkpoints first failed."""
    r = subprocess.run([sys.executable, "-c", f"import training.{package}"], cwd=str(REPO),
                       env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.parametrize("module", ["training.backends", "training.checkpoints.interchange"])
def test_a_worker_environment_needs_no_state_client(module):
    """A worker unpickles functions and losses of `training.backends` in its own environment, which has no
    tinkercloud_state_client. The wire models imported it through the checkpoint store, and every
    forward_backward failed in the worker."""
    code = f"import sys; sys.modules['tinkercloud_state_client'] = None; import {module}"
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO),
                       env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr[-2000:]
