"""The control listener takes the API key and the unix sockets are owner-only: a local user
who can reach the socket still cannot register, unregister or record anything."""
import os
import socket
import stat

import httpx

from training.gateway.app import build_faces
from training.gateway.registry import Registry
from training.gateway.sessions import SessionStore
from training.gateway.sockets import bind_unix_socket

from .support import API_KEY, config, run

ROW = {"name": "fake", "backend": "fake", "gpus": [], "socket": "/tmp/fake.sock", "pid": 1, "base_model_sampling": False,
       "supported_models": []}


def test_the_engines_listener_refuses_a_request_without_the_api_key():
    async def main():
        faces = build_faces(config(), Registry(), SessionStore(None))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=faces.control), base_url="http://g") as c:
            for headers in ({}, {"X-API-Key": "wrong"}):
                assert (await c.post("/engines/register", json=ROW, headers=headers)).status_code == 401
                assert (await c.get("/engines", headers=headers)).status_code == 401
                assert (await c.post("/engines/fake/heartbeat", headers=headers)).status_code == 401
                assert (await c.delete("/engines/fake", headers=headers)).status_code == 401
                assert (await c.delete("/engines/fake/models/m", headers=headers)).status_code == 401
            ok = {"X-API-Key": API_KEY}
            r = await c.post("/engines/register", json=ROW, headers=ok)
            assert r.status_code == 200, r.text
            assert [e["name"] for e in (await c.get("/engines", headers=ok)).json()["engines"]] == ["fake"]
    run(main())


def test_unix_sockets_are_owner_only_from_the_moment_they_are_bound(tmp_path, monkeypatch):
    """A chmod after bind leaves the socket at the umask's 0755 until it runs; the umask is the caller's again after."""
    path = str(tmp_path / "s.sock")
    modes_at_bind = []

    class RecordingSocket(socket.socket):
        def bind(self, address):
            super().bind(address)
            modes_at_bind.append(stat.S_IMODE(os.stat(address).st_mode))

    monkeypatch.setattr(socket, "socket", RecordingSocket)
    caller_umask = os.umask(0o022)
    try:
        sock = bind_unix_socket(path)
    finally:
        umask_after = os.umask(caller_umask)
    try:
        assert modes_at_bind == [0o600]
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert umask_after == 0o022
    finally:
        sock.close()
