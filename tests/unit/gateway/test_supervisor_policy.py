"""The supervisor's choice when a worker exits, over workers that are pipes, not processes: before it served,
stop; after, replace, until more than five died within ten seconds. `test_supervise.py` runs real workers."""
import itertools
import os
import signal
import threading
from types import SimpleNamespace

import pytest

from training.gateway import serve


class _Worker:
    """Exits as soon as it starts: its sentinel is the read end of a pipe whose write end `start` closes."""
    serves = True
    pids = itertools.count(100)
    started: list = []

    def __init__(self, target, args, name):
        self.serving = args[3]
        self.sentinel, self._w = os.pipe()
        self.pid, self.exitcode = next(self.pids), None

    def start(self):
        type(self).started.append(self.pid)
        if self.serves:
            self.serving.set()
        os.close(self._w)
        self.exitcode = -signal.SIGKILL

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


@pytest.fixture
def workers(monkeypatch):
    _Worker.started = []
    monkeypatch.setattr(serve, "preflight", lambda config: None)
    monkeypatch.setattr(serve.multiprocessing, "get_context",
                        lambda method: SimpleNamespace(Event=threading.Event, Process=_Worker))
    return _Worker


CONFIG = SimpleNamespace(gateway=SimpleNamespace(workers=2))


def test_a_worker_that_exits_before_it_served_stops_the_parent_unreplaced(workers, monkeypatch):
    """Catches a startup fault replaced forever: no worker ever serves, the parent must stop with 1."""
    monkeypatch.setattr(workers, "serves", False)
    assert serve.supervise(CONFIG, None, None) == 1
    assert len(workers.started) == 2


def test_the_sixth_death_within_ten_seconds_stops_the_parent(workers):
    """Catches the cap gone (an endless crash loop) or off by one: five deaths are replaced, the sixth stops."""
    assert serve.supervise(CONFIG, None, None) == 1
    assert len(workers.started) == 2 + 5


def test_deaths_further_apart_than_the_window_are_replaced_without_end(workers, monkeypatch):
    """Catches a cap that counts every death ever: deaths eleven seconds apart never stop the parent."""
    clock = itertools.count(0, 11)
    monkeypatch.setattr(serve.time, "monotonic", lambda: next(clock))
    start = workers.start

    def start_until_stopped(self):
        if len(workers.started) == 40:
            raise serve._Stop   # as SIGTERM would
        start(self)
    monkeypatch.setattr(workers, "start", start_until_stopped)
    assert serve.supervise(CONFIG, None, None) == 0
    assert len(workers.started) == 40


def test_the_parent_gives_back_the_signal_handlers_it_took(workers):
    """Catches the supervisor's SIGTERM handler left installed after it returns (process-wide state)."""
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    serve.supervise(CONFIG, None, None)
    assert {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)} == before
