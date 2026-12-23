"""A server started as an OwnedProcess leaves nothing running, however its owner or the server itself ends."""
import os
import signal
import subprocess
import sys
import time

import pytest

from tinkercloud.training.backends.common import owned_process
from tinkercloud.training.backends.common.owned_process import OwnedProcess

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

# As vLLM: a server whose engine is a process of its own. Each writes its pid once its signal handler is set.
SERVER = """
import os, signal, subprocess, sys, time
engine = "import os, signal, sys, time; signal.signal(signal.SIGTERM, {on_term}); print(os.getpid(), flush=True); time.sleep(600)"
subprocess.Popen([sys.executable, "-c", engine])
print(os.getpid(), flush=True)
time.sleep(600)
"""
OWNER = """
import os, signal, subprocess, sys, time
if sys.argv[3:] == ["dies-in-start"]:
    popen = subprocess.Popen
    def start(args, **kw):
        proc = popen(args, **kw)
        if args[1] == "-c":   # the server, not the watchdog
            os.kill(os.getpid(), signal.SIGKILL)
        return proc
    subprocess.Popen = start
from tinkercloud.training.backends.common.owned_process import OwnedProcess
with open(sys.argv[1], "ab") as log:
    owned = OwnedProcess([sys.executable, "-c", sys.argv[2]], log, grace_s=1.0)
time.sleep(600)
"""


def _server(on_term="signal.SIG_DFL"):
    return SERVER.replace("{on_term}", on_term)


def _wait(cond, what, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < deadline, what
        time.sleep(0.05)


def _pids(log):
    """The server's and its engine's, once both run."""
    _wait(lambda: len(log.read_text().split()) == 2, f"no two pids: {log.read_text()}")
    return [int(pid) for pid in log.read_text().split()]


def _watchdogs():
    found = subprocess.run(["pgrep", "-f", f"^{sys.executable} -I -S {owned_process.__file__}"], capture_output=True, text=True)
    return [int(pid) for pid in found.stdout.split()]


def _gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


@pytest.mark.parametrize("on_term", ["signal.SIG_DFL", "signal.SIG_IGN"], ids=["ends-on-sigterm", "ignores-sigterm"])
@pytest.mark.parametrize("children_too", [False, True], ids=["owner", "owner-and-its-children"])
def test_a_killed_owner_leaves_neither_the_server_nor_its_engine(tmp_path, on_term, children_too):
    """Catches a SIGKILL that reaches the server alone, and a watchdog a Ray worker kills with its other children."""
    log = tmp_path / "log"
    log.touch()
    owner = subprocess.Popen([sys.executable, "-c", OWNER, str(log), _server(on_term)])
    try:
        pids = _pids(log)
        children = subprocess.run(["ps", "-o", "pid=", "--ppid", str(owner.pid)], capture_output=True, text=True).stdout.split()
        assert len(children) == 1, "the server alone is the owner's child"
        owner.kill()
        for child in children if children_too else []:
            os.kill(int(child), signal.SIGKILL)
        _wait(lambda: all(map(_gone, pids)), f"still running: {pids}")
    finally:
        owner.kill()
        owner.wait()


def test_an_owner_killed_as_it_starts_the_server_leaves_nothing(tmp_path):
    """Catches a watchdog that hears of the server from the owner."""
    log = tmp_path / "log"
    log.touch()
    server = f"{_server()}# {tmp_path}"   # to find this test's server by its command line
    assert subprocess.run([sys.executable, "-c", OWNER, str(log), server, "dies-in-start"]).returncode == -signal.SIGKILL
    _wait(lambda: not _watchdogs(), "the watchdog still waits")
    assert all(_gone(int(pid)) for pid in log.read_text().split())
    assert subprocess.run(["pgrep", "-f", f"# {tmp_path}"]).returncode == 1, "the server still runs"


def test_stop_needs_no_watchdog(tmp_path):
    """Catches a stop that leaves the signals to a watchdog that has died."""
    with open(tmp_path / "log", "ab") as log:
        owned = OwnedProcess([sys.executable, "-c", _server()], log, grace_s=5.0)
    pids = _pids(tmp_path / "log")
    [watchdog] = _watchdogs()
    os.kill(watchdog, signal.SIGKILL)
    owned.stop()
    assert all(map(_gone, pids))


def test_stop_returns_when_both_are_gone_and_can_be_called_again(tmp_path):
    with open(tmp_path / "log", "ab") as log:
        owned = OwnedProcess([sys.executable, "-c", _server()], log, grace_s=5.0)
    pids = _pids(tmp_path / "log")
    owned.stop()
    assert all(map(_gone, pids)) and owned.poll() == -signal.SIGTERM
    owned.stop()


def test_a_process_whose_name_is_no_utf8_does_not_stop_the_stop(tmp_path):
    """Catches a scan of /proc that decodes names: the kernel cuts them at 15 bytes, inside a character too."""
    named = tmp_path / ("a" * 14 + "\u00e9")
    named.symlink_to("/bin/sleep")
    other = subprocess.Popen([str(named), "600"])
    try:
        with pytest.raises(UnicodeDecodeError):
            open(f"/proc/{other.pid}/stat", encoding="utf-8").read()
        with open(tmp_path / "log", "ab") as log:
            owned = OwnedProcess([sys.executable, "-c", _server()], log, grace_s=5.0)
        pids = _pids(tmp_path / "log")
        owned.stop()
        assert all(map(_gone, pids))
    finally:
        other.kill()
        other.wait()


def test_stop_ends_a_process_whose_main_thread_has_ended(tmp_path):
    """Catches a zombie taken for a process that has ended: with a thread left, it still holds its memory."""
    server = ("import ctypes, os, threading, time; threading.Thread(target=time.sleep, args=(600,)).start(); "
              "print(os.getpid(), flush=True); ctypes.CDLL(None).pthread_exit(None)")
    with open(tmp_path / "log", "ab") as log:
        owned = OwnedProcess([sys.executable, "-c", server], log, grace_s=5.0)
    _wait(lambda: (tmp_path / "log").read_text(), "the server did not start")
    pid = int((tmp_path / "log").read_text())
    _wait(lambda: _gone(pid), "its main thread still runs")
    owned.stop()
    assert not os.path.exists(f"/proc/{pid}/task") or os.listdir(f"/proc/{pid}/task") == [str(pid)]


def test_stop_ends_the_engine_of_a_server_that_died_first(tmp_path):
    """Catches a stop that returns because the server has exited."""
    with open(tmp_path / "log", "ab") as log:
        owned = OwnedProcess([sys.executable, "-c", _server()], log, grace_s=5.0)
    pids = _pids(tmp_path / "log")
    os.kill(next(pid for pid in pids if os.getpgid(pid) == pid), signal.SIGKILL)
    _wait(lambda: owned.poll() is not None, "the server did not die")
    owned.stop()
    assert all(map(_gone, pids))


def test_a_command_that_does_not_start_raises_and_leaves_no_watchdog(tmp_path):
    with open(tmp_path / "log", "ab") as log, pytest.raises(FileNotFoundError):
        OwnedProcess(["/no/such/server"], log)
    _wait(lambda: not _watchdogs(), "the watchdog still waits")
