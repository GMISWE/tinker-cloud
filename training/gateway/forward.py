"""Engine-side HTTP clients: one connection pool per engine socket, and the forward step itself.

`AiohttpClient` is the one the gateway runs on: aiohttp's connector keeps a deque of idle
connections per host and pops one per request, and its parser is C. `HttpxClient` stays as
the measurement baseline: httpcore's pool scans every queued request against every pooled
connection on each pool event (`_async/connection_pool.py` `_assign_requests_to_connections`,
encode/httpcore#1035), 29 req/s against the engine's 804 at 256 in flight.

Both read the engine's whole response before the status goes to the SDK: an engine that
dies mid-response is then a 503, never a 200 with a cut-off body.

A failure after the connect is reported, never retried: the gateway cannot know whether
the engine read a request before the connection died, and a replayed `optim_step` would
run twice. The SDK retries a 503 itself. A refused connect (`EngineNotConnected`) sent
nothing; the gateway may send that request to another engine.
"""
import asyncio
import logging
from typing import AsyncIterator, Dict, List, Protocol, Tuple, Union

import aiohttp
import httpx
import yarl

from ..config import GatewayConfig
from ..utils.helpers import BASE_MODEL_HEADER, MODEL_ID_HEADER, PINNED_VERSION_HEADER
from . import sockets
from .registry import EngineRow, Registry

logger = logging.getLogger(__name__)

Headers = List[Tuple[bytes, bytes]]
Body = Union[bytes, AsyncIterator[bytes]]

# each hop frames its own messages; date and server are uvicorn's own on the way back. Host stays:
# the engine builds the download URLs it hands out from it, and the SDK must be able to reach them.
# hop-by-hop framing, and the three headers only the gateway sets: an SDK's copy is dropped, never forwarded
REQUEST_DROP = frozenset({b"connection", b"keep-alive", b"content-length", b"transfer-encoding",
                          MODEL_ID_HEADER.lower().encode(), PINNED_VERSION_HEADER.lower().encode(),
                          BASE_MODEL_HEADER.lower().encode()})
RESPONSE_DROP = frozenset({b"connection", b"keep-alive", b"transfer-encoding", b"date", b"server"})
# aiohttp would add these on its own; the engine sees only what the SDK sent
AUTO_HEADERS = ("User-Agent", "Accept", "Accept-Encoding", "Content-Type")


class EngineUnreachable(Exception):
    """The socket refused, vanished, or closed before a whole response arrived."""


class EngineNotConnected(EngineUnreachable):
    """The connect itself failed: no byte of the request, body included, was sent or read."""


class EngineResponse:
    __slots__ = ("status", "headers", "body")

    def __init__(self, status: int, headers: Headers, body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body


class EngineClient(Protocol):
    async def request(self, method: str, target: str, headers: Headers, body: Body) -> EngineResponse: ...
    async def aclose(self) -> None: ...


class AiohttpClient:
    def __init__(self, uds: str, pool: int, connect_timeout_s: float, keepalive_s: float) -> None:
        self._session = aiohttp.ClientSession(
            connector=aiohttp.UnixConnector(path=uds, limit=pool, keepalive_timeout=keepalive_s),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=connect_timeout_s),   # no total deadline: the engine's long polls (up to 40 s) bound a call
            auto_decompress=False, skip_auto_headers=AUTO_HEADERS,
        )

    async def request(self, method: str, target: str, headers: Headers, body: Body) -> EngineResponse:
        hdrs = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in headers]
        data = body if isinstance(body, bytes) else _chunks(body)
        try:
            url = yarl.URL("http://engine" + target, encoded=True)   # the SDK's percent-encoding stays as sent
            async with self._session.request(method, url, headers=hdrs, data=data) as r:
                content = await r.read()
                return EngineResponse(r.status, list(r.raw_headers), content)
        except aiohttp.ClientConnectorError as exc:
            raise EngineNotConnected(f"{type(exc).__name__}: {exc}") from exc
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise EngineUnreachable(f"{type(exc).__name__}: {exc}") from exc

    async def aclose(self) -> None:
        await self._session.close()


async def _chunks(body: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    async for chunk in body:   # a body that fails mid-way propagates: the engine sees a cut-off chunked body
        if chunk:
            yield chunk


class HttpxClient:
    def __init__(self, uds: str, pool: int, connect_timeout_s: float, keepalive_s: float) -> None:
        limits = httpx.Limits(max_connections=pool, max_keepalive_connections=pool, keepalive_expiry=keepalive_s)
        self._client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=uds, limits=limits),
            base_url="http://engine", timeout=httpx.Timeout(None, connect=connect_timeout_s),
        )

    async def request(self, method: str, target: str, headers: Headers, body: Body) -> EngineResponse:
        req = self._client.build_request(method, target, headers=headers, content=body)
        try:
            r = await self._client.send(req)
        except httpx.ConnectError as exc:
            raise EngineNotConnected(f"{type(exc).__name__}: {exc}") from exc
        except httpx.TransportError as exc:
            raise EngineUnreachable(f"{type(exc).__name__}: {exc}") from exc
        return EngineResponse(r.status_code, list(r.headers.raw), r.content)

    async def aclose(self) -> None:
        await self._client.aclose()


def make_client(kind: str, uds: str, pool: int, connect_timeout_s: float, keepalive_s: float) -> EngineClient:
    if kind == "aiohttp":
        return AiohttpClient(uds, pool, connect_timeout_s, keepalive_s)
    if kind == "httpx":
        return HttpxClient(uds, pool, connect_timeout_s, keepalive_s)
    raise ValueError(f"unknown engine client {kind!r}")


def engine_pool(gateway: GatewayConfig) -> int:
    """Connections each gateway worker may hold to one engine: the workers' pools together stay one below the
    engine socket's queue, the slot left for the gateway's own liveness probe (`sockets.refuses`). On macOS a
    connect past a full queue is refused as a dead engine's is, so a larger pool marks a live engine DOWN under a
    burst. `pool_size` unset takes the most that fits; a set one that does not fit is refused."""
    queued = min(sockets.ENGINE_BACKLOG, sockets.listen_limit())
    most = (queued - 1) // gateway.workers
    if most < 1:
        raise ValueError(f"--workers {gateway.workers} share the host's socket queue of {queued} (somaxconn), less "
                         f"one for the gateway's probe: fewer than one connection to an engine each")
    if gateway.pool_size is None:
        return most
    if gateway.pool_size > most:
        raise ValueError(f"--pool {gateway.pool_size} with {gateway.workers} worker(s) opens up to "
                         f"{gateway.pool_size * gateway.workers} connections to one engine; the host queues {queued} "
                         f"on a socket (somaxconn) and the gateway keeps one for its probe, so --pool may be at most {most}")
    return gateway.pool_size


class Pool:
    """One client per engine start, opened on first use and closed when the engine's row is dropped. A request decided on a
    row that is replaced meanwhile fails on its own start's socket, and takes no later request with it."""

    def __init__(self, gateway: GatewayConfig, registry: Registry) -> None:
        self._gw = gateway
        self._size = engine_pool(gateway)
        self._clients: Dict[str, EngineClient] = {}   # by socket
        registry.on_drop(self._drop)

    def client_for(self, row: EngineRow) -> EngineClient:
        client = self._clients.get(row.socket)
        if client is None:   # this worker's first request since the engine's row appeared or was replaced
            client = make_client(self._gw.client, row.socket, self._size, self._gw.connect_timeout_s, self._gw.keepalive_s)
            self._clients[row.socket] = client
        return client

    def _drop(self, row: EngineRow) -> None:
        client = self._clients.pop(row.socket, None)
        if client is not None:
            asyncio.get_running_loop().create_task(client.aclose())

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()


async def forward(client: EngineClient, method: str, path: str, query: bytes, headers: Headers,
                  add_headers: Headers, body: Body) -> EngineResponse:
    """Move the request to the engine with its body untouched and the hop-by-hop headers replaced."""
    target = f"{path}?{query.decode()}" if query else path
    fwd = [(k, v) for k, v in headers if k.lower() not in REQUEST_DROP] + list(add_headers)
    resp = await client.request(method, target, fwd, body)
    resp.headers = [(k, v) for k, v in resp.headers if k.lower() not in RESPONSE_DROP]
    return resp
