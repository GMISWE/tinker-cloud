"""A forked worker never returns into the supervisor: it leaves with its own status, and a worker that
raised leaves its traceback on stderr. The supervisor runs in a subprocess because it forks."""
import os
import subprocess
import sys

import pytest

SUPERVISOR = """
import sys
from types import SimpleNamespace
from tinkercloud.training.gateway import __main__ as gateway

how = sys.argv[1]

def serve(config, sockets):
    if how == "raise":
        raise RuntimeError("worker broke")
    if how == "exit":
        sys.exit(3)

gateway.serve = serve
sys.exit(gateway.supervise(SimpleNamespace(gateway=SimpleNamespace(workers=2)), []))
"""


def _supervise(how):
    return subprocess.run([sys.executable, "-c", SUPERVISOR, how], capture_output=True, text=True,
                          env=dict(os.environ), timeout=60)


def test_workers_that_return_leave_with_status_zero():
    done = _supervise("return")
    assert (done.returncode, done.stderr) == (0, "")


@pytest.mark.parametrize("how, traceback_line", [("raise", "RuntimeError: worker broke"), ("exit", "SystemExit: 3")])
def test_a_worker_that_raises_or_exits_leaves_its_traceback_and_status_one(how, traceback_line):
    done = _supervise(how)
    assert done.returncode == 1
    assert done.stderr.count(traceback_line) == 2           # one traceback per worker
    assert done.stderr.count("exited 1") == 2               # the supervisor names each failed worker
