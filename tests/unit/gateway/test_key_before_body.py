"""The SDK face decides on the key from the headers: the body of a request it refuses is discarded, never held."""
import asyncio
import tracemalloc

import orjson
import pytest
from fastapi.routing import APIRoute

from training.gateway import routing, signal_free_server
from training.gateway.app import build_faces
from training.gateway.registry import Registry
from training.gateway.sockets import bind_tcp_socket

from .support import config, run

CHUNK = 1 << 20
CHUNKS = 32


def _posts(sdk):
    """Every POST path the face serves itself, and every one it opens the body of to route."""
    own = {r.path.replace("{session_id}", "s") for r in sdk.routes
           if isinstance(r, APIRoute) and "POST" in r.methods and r.path != "/{path:path}"}
    assert own, "the face lists no route of its own"
    return sorted(own | routing.BODY_ID_OPS | routing.DECIDE_BODY_OPS)


@pytest.mark.parametrize("key", [None, b"wrong"])
def test_no_post_route_holds_the_body_of_a_request_without_a_valid_key(key):
    """Catches the key checked in a route's dependency or after `read_body`: the answer is the same 401, but
    the whole body is in memory by then."""
    async def main():
        sdk = build_faces(config(), Registry()).sdk
        headers = [(b"host", b"gateway"), (b"content-type", b"application/json")]
        if key is not None:
            headers.append((b"x-api-key", key))
        for path in _posts(sdk):
            sent, left = [], CHUNKS

            async def receive():
                nonlocal left
                left -= 1
                return {"type": "http.request", "body": bytes(CHUNK), "more_body": left > 0}

            async def send(message):
                sent.append(message)
            tracemalloc.start()
            try:
                await sdk({"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
                           "headers": headers, "server": ("127.0.0.1", 8000)}, receive, send)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert sent[0]["status"] == 401, (path, sent)
            assert orjson.loads(sent[1]["body"])["path"] == path
            assert peak < 4 * CHUNK, f"{path}: {peak >> 20} MB held of {CHUNKS} MB sent"
    run(main())


def test_a_refused_connection_still_idles_out(monkeypatch):
    """Catches a 401 sent ahead of the body: uvicorn cancels its keep-alive timer on the body that follows the
    answer and arms no other, so the idle connection stays open for good."""
    monkeypatch.setattr(signal_free_server, "KEEPALIVE_S", 1)

    async def main():
        cfg = config()
        sock = bind_tcp_socket("127.0.0.1", 0)
        server = signal_free_server.signal_free_server(build_faces(cfg, Registry()).sdk, cfg, "off")
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            reader, writer = await asyncio.open_connection(*sock.getsockname()[:2])
            writer.write(b"POST /api/v1/create_session HTTP/1.1\r\nHost: gateway\r\nContent-Length: 2\r\n\r\n")
            await writer.drain()
            await asyncio.sleep(0.3)   # the server has the headers alone
            writer.write(b"{}")
            answer = await asyncio.wait_for(reader.read(), 5)   # to the server's close
            assert answer.startswith(b"HTTP/1.1 401 ")
            writer.close()
        finally:
            server.should_exit = True
            await serving
    run(main())
