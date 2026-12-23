"""Fixtures for the gateway tests: a recording engine on a unix socket and a gateway driven in-process."""
import asyncio
import contextlib
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
import orjson
import uvicorn

from training.config import EngineEntry, EnginesTable, TrainingConfig
from training.gateway.app import build_faces
from training.gateway.registry import Registry
from .sync_store import SessionStore
from training.gateway.sockets import bind_unix_socket

API_KEY = "gw-test-key"
VARIANTS = ["aiohttp", "httpx"]   # engine-side clients: the one the gateway runs on, and the baseline
HEX = "0123456789abcdef"
MODEL = f"model_fake_{HEX}"


ONE_ENGINE = EnginesTable(entries=[EngineEntry(name="fake", backend="fake")])


def config(client: str = "aiohttp", engines: Optional[EnginesTable] = ONE_ENGINE, session_timeout_s: float = -1,
           session_reap_interval_s: float = 60.0, storage: Optional[dict] = None, **gateway: Any) -> TrainingConfig:
    """`engines` None: TINKERCLOUD_ENGINES unset. Of the environment only the suite's state server is read."""
    return TrainingConfig.from_env({
        "auth": {"api_key": API_KEY},
        "gateway": {"client": client, "connect_timeout_s": 1.0, **gateway},
        "engines": engines, "session_timeout_s": session_timeout_s,
        "session_reap_interval_s": session_reap_interval_s,
        "storage": {"state_url": os.environ["TINKERCLOUD_STATE_URL"], **(storage or {})},
        "external_weights": {"url_signing_key": "k"},
    }, environ={})


class RecordingEngine:
    """An ASGI app standing in for an engine; each request is recorded with its headers folded to a dict and as
    the raw list (`raw_headers`, a duplicate name shows there). `/api/v1/echo` returns the body; `/api/v1/status/<n>` answers n
    with a JSON error body; `/api/v1/stream/<mb>` streams that many MB; `/health` reports `model_ids` to the key;
    `resolve_sampler_target` answers `target`; `create_model` echoes the id header; `delete_model` of an
    id in `gone` is 404; anything else answers 200 JSON. `on_request` runs before each answer."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.model_ids: List[str] = []
        self.now = lambda: datetime.now(timezone.utc)   # /health's timestamp
        self.created_at: Dict[str, str] = {}   # what /health reports as model_created_at
        self.target: Dict[str, Any] = {"model_id": MODEL, "pinned_version": 3, "base_model": "fake/tiny"}
        self.gone: set = set()
        self.answers: Dict[str, int] = {}   # path -> status to answer with an error body, whatever the route
        self.on_request: Optional[Any] = None   # a coroutine it returns is awaited before the answer (a test holds the request)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        body = b""
        while True:
            m = await receive()
            body += m.get("body", b"")
            if not m.get("more_body", False):
                break
        raw = [(k.decode().lower(), v.decode("latin-1")) for k, v in scope["headers"]]
        headers = dict(raw)
        path = scope["path"]
        self.requests.append({"method": scope["method"], "path": path, "query": scope["query_string"].decode(),
                              "headers": headers, "raw_headers": raw, "body": body})
        if self.on_request is not None:
            held = self.on_request(self.requests[-1])
            if held is not None:
                await held
        if path.startswith("/api/v1/status/") or path in self.answers:
            status = self.answers[path] if path in self.answers else int(path.rsplit("/", 1)[1])
            doc = orjson.dumps({"error": f"engine says {status}", "status_code": status, "path": path})
            await _respond(send, status, [(b"content-type", b"application/json")], doc)
        elif path == "/api/v1/echo":
            ct = headers.get("content-type", "application/octet-stream").encode()
            await _respond(send, 200, [(b"content-type", ct), (b"x-engine", b"yes")], body)
        elif path.startswith("/api/v1/stream/"):
            mb = int(path.rsplit("/", 1)[1])
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/octet-stream")]})
            chunk = bytes(range(256)) * 4096   # 1 MB
            for _ in range(mb):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        elif path in ("/health", "/api/v1/health"):
            # as the engine does: the ids only to the key, so a gateway call that loses its key sees null
            keyed = headers.get("x-api-key") == API_KEY
            await _json(send, 200, {"status": "healthy", "version": "t", "ray_initialized": False,
                                    "active_training_clients": len(self.model_ids),
                                    "model_ids": list(self.model_ids) if keyed else None,
                                    "timestamp": self.now().isoformat(),
                                    "model_created_at": dict(self.created_at) if keyed else None, "futures_count": 0})
        elif path == "/api/v1/resolve_sampler_target":
            await _json(send, 200, self.target)
        elif path == "/api/v1/create_model":
            # the stand-in echoes the gateway's header back as the model id; a create sent without one echoes null
            await _json(send, 200, {"request_id": f"req_fake_{HEX}", "model_id": headers.get("x-model-id")})
        elif path == "/api/v1/delete_model":
            try:
                model_id = orjson.loads(body)["model_id"]
            except (orjson.JSONDecodeError, KeyError, TypeError):   # a proto or empty body in a route sweep
                model_id = None
            if model_id in self.gone:
                await _json(send, 404, {"error": f"'{model_id}'", "status_code": 404, "path": path})
            else:
                await _json(send, 200, {"model_id": model_id, "status": "deleted"})
        else:
            await _json(send, 200, {"ok": True, "path": path})


async def _respond(send, status: int, headers, body: bytes) -> None:
    headers = list(headers) + [(b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _json(send, status: int, doc: dict) -> None:
    await _respond(send, status, [(b"content-type", b"application/json")], orjson.dumps(doc))


@contextlib.asynccontextmanager
async def serve_uds(app, path: str):
    """uvicorn on a unix socket, in this event loop, until the block ends."""
    sock = bind_unix_socket(path)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off", timeout_keep_alive=300))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started and not task.done():
        await asyncio.sleep(0.01)
    if task.done():
        await task
    try:
        yield server
    finally:
        server.should_exit = True
        await task


class Harness:
    """A gateway (one client variant) over an in-memory registry and store, an engine on a socket, and HTTP clients for both faces."""

    def __init__(self, tmp: str, client: str = "aiohttp",
                 engines: Optional[EnginesTable] = ONE_ENGINE, registry: Optional[Registry] = None,
                 session_timeout_s: float = -1, session_reap_interval_s: float = 60.0, storage: Optional[dict] = None, **gateway: Any) -> None:
        """`registry`: one that already holds rows, as engines.db does when the gateway restarts."""
        self.tmp = tmp
        self.registry = registry if registry is not None else Registry()
        self.store = SessionStore()
        self.cfg = config(client, engines, session_timeout_s, session_reap_interval_s,
                          {"metadata_dir": os.path.join(tmp, "meta"), **(storage or {})}, **gateway)
        faces = build_faces(self.cfg, self.registry)
        self.app = faces.sdk
        self.gateway = self.app.state.gateway
        self.store.claims = self.gateway._claims
        self.sdk = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://gateway", timeout=30)
        self.control = httpx.AsyncClient(transport=httpx.ASGITransport(app=faces.control), base_url="http://gateway",
                                         headers={"X-API-Key": API_KEY})   # engines hold the key too
        self.engine = RecordingEngine()
        self.engine_socket = os.path.join(tmp, "fake.sock")

    # the fake engine on its own socket ("" = engine_socket)
    async def register(self, name: str = "fake", socket: str = "", pid: int = 4242,
                       base_model_sampling: bool = False, supported_models: Optional[List[str]] = None) -> httpx.Response:
        """`supported_models`: the base models the engine declares (none by default)."""
        return await self.control.post("/engines/register", json={
            "name": name, "backend": "fake", "gpus": [], "socket": socket or self.engine_socket, "pid": pid,
            "base_model_sampling": base_model_sampling,
            "supported_models": [{"model_name": m, "max_context_length": 512} for m in supported_models or []]})

    async def post(self, path: str, body: bytes = b"", key: str = API_KEY, **headers: str) -> httpx.Response:
        h = {"X-API-Key": key} if key else {}
        h.update(headers)
        return await self.sdk.post(path, content=body, headers=h)

    async def post_json(self, path: str, doc: dict, key: str = API_KEY) -> httpx.Response:
        return await self.post(path, orjson.dumps(doc), key=key, **{"content-type": "application/json"})

    async def get(self, path: str, key: str = API_KEY) -> httpx.Response:
        return await self.sdk.get(path, headers={"X-API-Key": key} if key else {})

    async def create_session(self) -> str:
        r = await self.post_json("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"})
        assert r.status_code == 200, r.text
        return r.json()["session_id"]

    def count_calls(self) -> List[int]:
        """[how many calls this gateway sends to the state server from now on]"""
        calls, send = [0], self.gateway.store._state._sent

        async def counted(call):
            calls[0] += 1
            return await send(call)
        self.gateway.store._state._sent = counted
        return calls

    async def close(self) -> None:
        await self.sdk.aclose()
        await self.control.aclose()
        await self.gateway.stop()


def run(coro) -> None:
    asyncio.run(coro)
