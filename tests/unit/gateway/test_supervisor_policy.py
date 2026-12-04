"""The supervisor's choice when a worker exits, over workers that are pipes, not processes: before it served,
stop; after, replace, until more than five died within ten seconds. `test_supervise.py` runs real workers."""
import itertools
import multiprocessing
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

    def kill(self):
        pass

    def is_alive(self):
        return False


@pytest.fixture
def workers(monkeypatch):
    _Worker.started = []
    monkeypatch.setattr(serve, "preflight", lambda config: None)
    monkeypatch.setattr(serve.multiprocessing, "get_context",
                        lambda method: SimpleNamespace(Event=threading.Event, Process=_Worker,
                                                      Pipe=multiprocessing.Pipe))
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
        if len(workers.started) == 39:
            os.kill(os.getpid(), signal.SIGTERM)   # the parent stops after this, the 40th, start
        start(self)
    monkeypatch.setattr(workers, "start", start_until_stopped)
    assert serve.supervise(CONFIG, None, None) == 0
    assert len(workers.started) == 40


def test_the_parent_gives_back_the_signal_handlers_it_took(workers):
    """Catches the supervisor's SIGTERM handler left installed after it returns (process-wide state)."""
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    serve.supervise(CONFIG, None, None)
    assert {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)} == before


def test_a_signal_during_a_workers_start_still_stops_that_worker(workers, monkeypatch):
    """Catches a stop raised from the signal handler: it can land between a worker's start and its record, and
    that worker is never stopped (the parent then waits for it at exit, and it serves on)."""
    monkeypatch.setattr(serve, "STOP_GRACE_S", 0.1)
    killed = []

    def start_and_signal(self):
        type(self).started.append(self.pid)
        self.serving.set()
        if len(workers.started) == 2:
            os.kill(os.getpid(), signal.SIGTERM)
    monkeypatch.setattr(workers, "start", start_and_signal)
    monkeypatch.setattr(workers, "is_alive", lambda self: self.pid not in killed)
    monkeypatch.setattr(workers, "kill", lambda self: killed.append(self.pid))
    assert serve.supervise(CONFIG, None, None) == 0
    assert sorted(killed) == sorted(workers.started) and len(killed) == 2
