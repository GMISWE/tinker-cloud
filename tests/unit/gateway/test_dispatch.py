"""The two faces are two apps: the control routes exist only on the control face, whatever the scope says;
a request without Host is refused."""
import orjson

from training.gateway.app import build_faces
from training.gateway.registry import Registry

from .support import API_KEY, config, run


def _scripted(messages):
    it = iter(messages)

    async def receive():
        return next(it)
    return receive


def _scope(server, path="/engines", method="GET", headers=()):
    return {"type": "http", "method": method, "path": path, "query_string": b"", "raw_path": path.encode(), "headers": list(headers), "server": server}


async def _call(app, scope, body=b""):
    sent = []

    async def send(m):
        sent.append(m)
    await app(scope, _scripted([{"type": "http.request", "body": body}]), send)
    return sent


def test_the_engines_routes_are_not_on_the_sdk_face_in_any_scope_shape():
    """Catches the control face mounted on the SDK app again behind a test of the ASGI scope:
    on the SDK face `/engines/register` is a forwarded path, 503 with no engine, never a registration."""
    async def main():
        registry = Registry()
        faces = build_faces(config("aiohttp"), registry)
        row = orjson.dumps({"name": "fake", "backend": "fake", "gpus": [], "socket": "/tmp/f.sock", "pid": 1,
                            "base_model_sampling": False})
        for server in (None, ("/tmp/control.sock", None), ("127.0.0.1", 8000)):
            headers = [(b"x-api-key", API_KEY.encode()), (b"host", b"gateway")]
            sent = await _call(faces.sdk, _scope(server, "/engines/register", "POST", headers), row)
            assert sent[0]["status"] == 503, (server, sent)
            assert registry.get("fake") is None
        for server in (None, ("127.0.0.1", 8000)):
            sent = await _call(faces.control, _scope(server, headers=[(b"x-api-key", API_KEY.encode())]))
            assert sent[0]["status"] == 200 and orjson.loads(sent[1]["body"]) == {"engines": []}, (server, sent)
    run(main())


def test_a_request_without_host_is_400_at_the_gateway():
    async def main():
        faces = build_faces(config("aiohttp"), Registry())
        scope = _scope(("127.0.0.1", 8000), "/api/v1/create_model", "POST", [(b"x-api-key", API_KEY.encode())])
        sent = await _call(faces.sdk, scope, b"{}")
        assert sent[0]["status"] == 400 and b"Host" in sent[1]["body"], sent
    run(main())
