"""Stopping the gateway's servers: a repeated stop still drains open requests, only a second signal forces; the
shared files are not left half open."""
import asyncio
import os
import re
import signal
import sqlite3

import pytest

from training.gateway import app as gateway_app
from training.gateway.app import build_faces, open_shared
from training.gateway.signal_free_server import on_stop_signals
from training.gateway.registry import Registry
from training.gateway.serve import GatewayServers
from training.gateway.sessions import SessionStore

from .support import config, run


def test_stopping_twice_still_drains_and_force_drops():
    """Catches a second `stop()` that forces: shutdown always stops twice (the engine's `also_stop`, then
    `serve_single`'s finally; `run` after the first server returns), and a forced server drops open requests."""
    servers = GatewayServers(build_faces(config(), Registry(), SessionStore(None)), config())
    servers.stop()
    servers.stop()
    assert [(s.should_exit, s.force_exit) for s in servers.servers] == [(True, False), (True, False)]
    servers.force()
    assert [(s.should_exit, s.force_exit) for s in servers.servers] == [(True, True), (True, True)]


def test_the_first_signal_stops_and_a_later_one_forces():
    """Catches a handler that forces on the first signal (open requests dropped at every SIGTERM) or never
    forces (a second Ctrl-C cannot end a drain that hangs)."""
    calls = []

    async def main():
        on_stop_signals(lambda: calls.append("stop"), lambda: calls.append("force"))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            os.kill(os.getpid(), sig)
            await asyncio.sleep(0.05)
    run(main())
    assert calls == ["stop", "force", "force"]


def test_a_store_that_cannot_open_closes_the_registry_opened_before_it(tmp_path, monkeypatch):
    """Catches `open_shared` leaking the registry's connection when the session store fails to open."""
    closed = []

    class Recording(Registry):
        def close(self) -> None:
            closed.append(self.path)
            super().close()
    monkeypatch.setattr(gateway_app, "Registry", Recording)
    cfg = config()
    cfg.storage.metadata_dir = tmp_path
    (tmp_path / "sessions.db").mkdir()   # a directory where the store's file goes
    with pytest.raises(sqlite3.OperationalError, match=re.escape("unable to open database file")):
        open_shared(cfg)
    assert closed == [tmp_path / "engines.db"]
