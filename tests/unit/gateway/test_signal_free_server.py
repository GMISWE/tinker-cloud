"""Stopping the gateway's servers: a repeated stop still drains open requests, only a second signal forces, and
a server that raises still lets the other drain before the gateway under them stops."""
import asyncio
import os
import signal

import pytest

from training.gateway.app import build_faces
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


def test_a_server_that_raises_lets_the_other_drain_before_the_gateway_stops(monkeypatch):
    """Catches `run` stopping the gateway (its pool, store and registry) under the other server's open requests
    when one server raises."""
    servers = GatewayServers(build_faces(config(), Registry(), SessionStore(None)), config())
    sdk, control = servers.servers
    order = []

    async def draining(sockets):
        sdk.started = True
        while not sdk.should_exit:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)   # an open request finishing
        order.append("sdk drained")

    async def failing(sockets):
        control.started = True
        await asyncio.sleep(0.05)
        raise RuntimeError("control server failed")
    monkeypatch.setattr(sdk, "serve", draining)
    monkeypatch.setattr(control, "serve", failing)
    stop = servers.gateway.stop

    async def recording_stop():
        order.append("gateway stopped")
        await stop()
    monkeypatch.setattr(servers.gateway, "stop", recording_stop)
    with pytest.raises(RuntimeError, match="control server failed"):
        run(servers.run(None, None))
    assert order == ["sdk drained", "gateway stopped"]
