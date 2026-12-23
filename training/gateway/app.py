"""The gateway: the SDK's face on the TCP listener, the control face (engines register and report) on the unix control socket.

The SDK face is a FastAPI app. It answers the session, sampler and health routes itself and
forwards everything else: `Decider.decide` picks the engine and the headers (the decision),
`forward.forward` moves the bytes. The control face is a second FastAPI app, with a pydantic
request model for each route with a body, and takes register, heartbeat, unregister and the
samplers an engine mints. Both faces share one `Gateway`; each is served on its own listener
(`serve.py`), so the control face does not exist on TCP.
"""
import asyncio
import functools
import logging
import time
import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import orjson
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, StrictBool, StrictInt, ValidationError, field_validator
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Receive, Scope, Send
from tinkercloud_state_client import StateRefused, StateUnavailable

from ..config import ENGINES_ENV, EnginesTable, TrainingConfig
from ..models.requests import (
    CreateSamplingSessionRequest,
    CreateSessionRequest,
    FinishSessionRequest,
    JoinSamplingSessionRequest,
    LOCAL_OWNER,
    DEFAULT_PROJECT,
    MAX_PAGE_LIMIT,
    SessionHeartbeatRequest,
    SessionSearchRequest,
    UnknownProject,
    require_known_projects,
)
from ..models.responses import (
    CAPABILITIES_VERSION,
    HEALTH_VERSION,
    SERVER_FEATURES,
    CreateSamplingSessionResponse,
    CreateSessionResponse,
    FinishSessionResponse,
    GetSamplerResponse,
    GetSessionResponse,
    HealthResponse,
    JoinSamplingSessionResponse,
    ListSessionsResponse,
    ModelInfo,
    ResolveSamplerTargetResponse,
    ServerCapabilities,
    SessionHeartbeatResponse,
    SessionSearchResponse,
    SessionSummary,
    str_metadata,
)
from ..utils.helpers import BASE_MODEL_SAMPLING_UNSUPPORTED, CREATE_NOT_SUBMITTED_HEADER, valid_engine_name
from ..checkpoints import CheckpointError
from ..utils.refusals import state_refusal, validation_refusal
from . import routing
from .decide import MODEL_SEQUENCE_CONFLICT, Decider, Headers, Reject, Route
from .sockets import refuses
from .forward import Body, EngineNotConnected, EngineResponse, EngineUnreachable, Pool, forward
from .reaper import ModelReaper
from .record_routes import add_record_routes
from .records import DurableRecords, RecordsNotTakenOver, RunNotFound
from .search import search, status_of
from .registry import EngineRow, Registry, RegistryConflict, RegistryUnavailable
from .sessions import CreateOutcome, SamplerCache, SessionStore

logger = logging.getLogger(__name__)

HEALTH_TIMEOUT_S = 1.5   # an engine that hangs is listed with an error inside the 2 s /health promises
_CREATE_NOT_SUBMITTED_HEADER = CREATE_NOT_SUBMITTED_HEADER.lower().encode()


class EngineUnhealthy(Exception):
    """The engine did not answer its /health with 200 in time; the message names the engine and why."""


class _Everything:
    def __contains__(self, _item: object) -> bool:
        return True


_EVERY_MODEL = _Everything()

ReadBody = Callable[[], Awaitable[bytes]]
StreamBody = Callable[[], Any]


class Reply:
    __slots__ = ("status", "headers", "body")

    def __init__(self, status: int, headers: Headers, body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body


def _json_reply(status: int, doc: dict) -> Reply:
    body = orjson.dumps(doc)
    return Reply(status, [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())], body)


def _error(status: int, message: str, path: str) -> Reply:
    """The same shape as the engine's own error handler, so the SDK sees one error format."""
    return _json_reply(status, {"error": message, "status_code": status, "path": path})


def _create_in_progress(model_id: str, path: str) -> Reply:
    """A client's delete or unload of a model whose create has no answer: the engine may not have seen the id
    yet, so its 404 would not mean "gone". The SDK retries a 409; the engine answers a delete during a
    running create the same way."""
    return _error(409, f"Model {model_id}: a create is in progress", path)


async def _send_delete(store: SessionStore, model_id: str,
                       send: Callable[[], Awaitable[EngineResponse]]) -> Tuple[EngineResponse, bool]:
    """Send a delete of `model_id` and say whether the engine's answer means the model is gone: a 2xx, or a
    404 when no running worker waited on a create for it when the delete was sent nor does now (a create
    answered in between may have reached the engine after the delete did)."""
    pending_at_send = store.create_pending(model_id)
    resp = await send()
    if 200 <= resp.status < 300:
        return resp, True
    return resp, resp.status == 404 and not pending_at_send and not store.create_pending(model_id)


class Gateway:
    """Everything the two faces share: the registry, the session store, the sampler cache, the
    engine pool, the decision, the reaper, and the gateway's own calls to an engine."""

    def __init__(self, config: TrainingConfig, registry: Registry, store: SessionStore) -> None:
        self.config = config
        self.registry = registry
        self.store = store
        self.samplers = SamplerCache(store)
        self.records = DurableRecords(config.storage)
        self.pool = Pool(config.gateway, registry)
        keys, self._own_key = config.auth.parsed_keys()   # None, None: auth off, the engine takes bare calls
        if keys is not None and not keys:
            raise ValueError("auth is enabled and the API key setting names no key")
        self.engines = config.engines   # None: TINKERCLOUD_ENGINES unset
        self.decider = Decider(keys, config.auth.api_key_header, registry, self.engines, self.samplers, store)
        if config.one_engine():   # rows written before the store named engines belong to the one engine
            up = registry.first_up()   # an engine that registered before this gateway started; never a DOWN row
            if up is not None:
                store.fill_engine(up.name)
            registry.on_register(lambda row: store.fill_engine(row.name))
        self.reaper = ModelReaper(self.free_model)
        self._tasks: List[asyncio.Task] = []

    # ------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._tasks.append(asyncio.create_task(self._refresh_forever(), name="registry-refresh"))
        cfg = self.config
        if cfg.session_timeout_s >= 0:
            # every claimed model is freed: the claim already took its rows, so "live" is everything; after
            # each tick the engine's models no row names are queued, for a later tick to claim
            self._tasks.append(asyncio.create_task(self.reaper.run_forever(
                cfg.session_reap_interval_s, lambda: self.store.claim_expired(cfg.session_timeout_s), lambda: _EVERY_MODEL,
                self.queue_orphans), name="session-reaper"))
            logger.info("Session reaper enabled: timeout=%ss interval=%ss", cfg.session_timeout_s, cfg.session_reap_interval_s)

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        await self.reaper.shutdown([])   # live models keep training through a gateway restart; pending reaps stay queued
        await self.pool.aclose()

    async def _refresh_forever(self) -> None:
        while True:
            await asyncio.sleep(self.config.gateway.registry_refresh_s)
            try:
                self.registry.refresh()
            except RegistryUnavailable:   # this period's rows stay; the next period reads again
                logger.exception("Registry refresh failed")

    # ------------------------------------------------------------ the forwarded path

    async def handle(self, method: str, path: str, query: bytes, headers: Headers,
                     read_body: ReadBody, stream_body: StreamBody) -> Reply:
        path = routing.canonical_path(path)
        if routing.reads_body(path):
            body = await read_body()
        else:
            body = b"" if method in ("GET", "HEAD") else stream_body()
        decision = await self._decide(path, query, headers, body)
        if isinstance(decision, Reject) and decision.status == 503:
            # this worker knows no engine: another worker may have taken the registration since its last refresh
            self.registry.refresh()
            decision = await self._decide(path, query, headers, body)
        if isinstance(decision, Reject):
            return _error(decision.status, decision.message, path)
        return await self._send(decision, method, path, query, headers, body)

    async def _decide(self, path: str, query: bytes, headers: Headers, body: Body) -> Union[Route, Reject]:
        """`Decider.decide`, once more where another engine may have the checkpoints of the one an id names."""
        read = body if isinstance(body, bytes) else None
        decision = self.decider.decide(path, query, headers, read)
        if isinstance(decision, Reject) and decision.checkpoints_of is not None:
            adopted = await self.records.adopted(*decision.checkpoints_of)
            if adopted is not None:
                return self.decider.decide(path, query, headers, read, adopted)
        return decision

    def _follow_model(self, model_id: str, engine: str) -> None:
        """Engine `engine` took the create of `model_id`. The one recorded for it is another where that one died and the
        checkpoint it loads was taken over; one that is up keeps the model it has."""
        recorded = self.decider.model_engine_name(model_id)
        if recorded is None or recorded == engine:
            return
        row = self.decider.current_row(recorded)
        if row is None or not row.up:
            self.store.move_model(model_id, engine)

    async def _send(self, decision: Route, method: str, path: str, query: bytes, headers: Headers, body: Body) -> Reply:
        if decision.drop_model is not None and self.store.create_pending(decision.drop_model):
            return _create_in_progress(decision.drop_model, path)
        if decision.record is not None:
            r = decision.record
            reserved_id = self.store.add_model(r.session_id, r.model_id, r.model_seq_id, r.base_model,
                                               decision.engine.name, r.create_hash)
            if reserved_id is None:
                return _error(409, MODEL_SEQUENCE_CONFLICT.format(r.model_seq_id), path)
            if reserved_id != r.model_id:
                return _error(503, f"route changed for model_seq_id {r.model_seq_id}; retry on its reserved engine", path)
        outcome: CreateOutcome = None
        gone = False                      # the engine's answer confirms the delete this request carried
        send = functools.partial(forward, self.pool.client_for(decision.engine), method, routing.wire_path(path), query, headers,
                                 decision.add_headers, body)
        try:
            if decision.drop_model is None:
                resp = await send()
            else:
                resp, gone = await _send_delete(self.store, decision.drop_model, send)
            outcome = 200 <= resp.status < 300
            if decision.record is not None and resp.status == 400 and any(
                k.lower() == _CREATE_NOT_SUBMITTED_HEADER and v == b"1" for k, v in resp.headers
            ):
                outcome = "not_submitted"
                resp.headers = [(k, v) for k, v in resp.headers if k.lower() != _CREATE_NOT_SUBMITTED_HEADER]
        except EngineUnreachable as exc:
            if isinstance(exc, EngineNotConnected):
                outcome = "not_connected"
            if _caused_by(exc, ClientDisconnect):
                raise                 # the SDK left mid-body: the engine is fine and nobody is left to answer
            logger.warning("Engine %s unreachable for %s %s: %s", decision.engine.name, method, path, exc)
            if refuses(decision.engine.socket):   # the process is gone: its models are too
                self.registry.mark_down(decision.engine)
                again = await self._decide(path, query, headers, body)
                if isinstance(again, Reject) and again.status == 404:
                    return _error(again.status, again.message, path)
                if outcome == "not_connected" and isinstance(again, Route) \
                        and decision.record is None and decision.drop_model is None:
                    # nothing reached the dead engine, the body included: the next engine takes the request.
                    # Each pass marks one engine DOWN, so this ends.
                    return await self._send(again, method, path, query, headers, body)
            self.registry.refresh()   # a replaced or departed engine is seen now, not at the next period
            return _error(503, f"engine {decision.engine.name} unreachable: {exc}", path)
        finally:
            if decision.record is not None:
                self.store.settle_model(decision.record.model_id, outcome)
        if decision.record is not None and outcome is True:
            self._follow_model(decision.record.model_id, decision.engine.name)
        if decision.drop_model is not None and gone:
            self.store.remove_model(decision.drop_model)
        elif decision.drop_model is not None and resp.status == 404:   # a create for the id began after the send
            return _create_in_progress(decision.drop_model, path)
        return Reply(resp.status, resp.headers, resp.body)

    # ------------------------------------------------------------ the gateway's own calls

    async def engine_call(self, engine: EngineRow, method: str, path: str, doc: Optional[dict]) -> EngineResponse:
        """A request of the gateway's own to an engine, with its API key; raises EngineUnreachable."""
        headers: Headers = [(b"host", b"gateway")]
        if self._own_key is not None:
            headers.append((self.config.auth.api_key_header.lower().encode(), self._own_key.encode()))
        body = b""
        if doc is not None:
            body = orjson.dumps(doc)
            headers.append((b"content-type", b"application/json"))
        return await forward(self.pool.client_for(engine), method, path, b"", headers, [], body)

    async def free_model(self, model_id: str, reason: str) -> None:
        """Delete a model on its engine and acknowledge the reap; never raises (FreeFn's contract)."""
        try:   # both reads may re-read engines.db
            name = self.decider.model_engine_name(model_id)   # where every request carrying the id went (Decider.decide)
            engine = self.decider.current_row(name) if name is not None else None
        except RegistryUnavailable as exc:
            logger.warning("Registry unreadable; model %s delete will be retried: %s", model_id, exc)
            self.store.retry_reap(model_id)
            return
        logger.info("Freeing model %s (%s)", model_id, reason)
        delete_confirmed = False
        if engine is not None and not engine.up:
            delete_confirmed = True   # its engine is DOWN: the model went with it
        elif name is None:
            logger.warning("Model %s: its engine cannot be determined (the id names none and none is recorded); "
                           "its delete will be retried", model_id)
        elif engine is None:
            delete_confirmed = True   # its engine unregistered; one that lives on and registers again has the
            # model queued again by the orphan sweep (queue_orphans), as a model no row names
        else:
            try:
                resp, delete_confirmed = await _send_delete(self.store, model_id, functools.partial(
                    self.engine_call, engine, "POST", "/api/v1/delete_model", {"model_id": model_id}))
                if not delete_confirmed and resp.status == 404:
                    logger.warning("Engine %s answered 404 to the delete of %s while a create for it was pending "
                                   "when the delete was sent or is now; it will be retried", engine.name, model_id)
                elif not delete_confirmed:
                    logger.error("Engine %s answered %d to the delete of %s; it will be retried: %s",
                                 engine.name, resp.status, model_id, resp.body[:500])
            except asyncio.CancelledError:
                self.store.retry_reap(model_id)
                raise
            except EngineUnreachable as exc:
                logger.error("Engine %s unreachable; model %s delete will be retried: %s", engine.name, model_id, exc)
        if delete_confirmed:
            self.store.remove_model(model_id)
        else:
            self.store.retry_reap(model_id)

    async def _engine_health(self, engine: EngineRow) -> HealthResponse:
        """The engine's /health with the gateway's key, its body checked once here; EngineUnhealthy when it
        does not answer 200 within HEALTH_TIMEOUT_S, or answers with a body that is no HealthResponse."""
        try:
            resp = await asyncio.wait_for(self.engine_call(engine, "GET", "/health", None), HEALTH_TIMEOUT_S)
        except (EngineUnreachable, asyncio.TimeoutError) as exc:
            raise EngineUnhealthy(f"engine {engine.name} unreachable: {exc}") from exc
        if resp.status != 200:
            raise EngineUnhealthy(f"engine {engine.name} answered {resp.status} to /health")
        try:
            return HealthResponse.model_validate(orjson.loads(resp.body))
        except (orjson.JSONDecodeError, ValidationError) as exc:   # the gateway's /health lists it, not fails
            raise EngineUnhealthy(f"engine {engine.name} answered /health with a body that is not one: {exc}") from exc

    async def queue_orphans(self) -> None:
        """Queue for deletion each UP engine's models that no row names (SessionStore.queue_orphans)."""
        for engine in self.registry.rows():
            if engine.up:
                await self._queue_orphans_of(engine)

    async def _queue_orphans_of(self, engine: EngineRow) -> None:
        """The engine's list is read before the store's rows: a model created after the read is not in it."""
        try:
            created_at = (await self._engine_health(engine)).model_created_at
        except EngineUnhealthy as exc:
            logger.warning("%s; its models are checked for a row on the next pass", exc)
            return
        if created_at is None:
            raise RuntimeError(f"engine {engine.name} sent no model_created_at to the gateway's key")
        orphans = self.store.queue_orphans(engine.name, created_at)
        if orphans:
            logger.warning("Engine %s holds %d model(s) no gateway row names; queued for deletion: %s",
                           engine.name, len(orphans), ", ".join(orphans))

    async def health(self, path: str, show_models: bool) -> Reply:
        """The gateway's health: 200 while its registry reads, whatever the engines' states.
        `engines` lists each registered engine UP or DOWN; an UP engine whose socket refuses a fresh connect
        is marked DOWN here. The UP engines are asked at once, so one that hangs costs
        HEALTH_TIMEOUT_S, not one per engine. Live model ids and their creation times, from the UP engines
        that answered, go only to a caller holding the key (`show_models`)."""
        self.registry.mark_refusing_down()
        rows = sorted(self.registry.rows(), key=lambda r: r.name)
        up = [r for r in rows if r.up]
        replies = await asyncio.gather(*(self._engine_health(r) for r in up), return_exceptions=True)
        answered: Dict[str, HealthResponse] = {}
        unhealthy: Dict[str, str] = {}
        for row, reply in zip(up, replies):
            if isinstance(reply, EngineUnhealthy):
                unhealthy[row.name] = str(reply)   # alive (its socket accepts) but not answering
            elif isinstance(reply, BaseException):
                raise reply
            else:
                answered[row.name] = reply
        engines = []
        for row in rows:
            entry: dict = {"name": row.name, "state": "UP" if row.up else "DOWN"}
            if row.name in unhealthy:
                entry["error"] = unhealthy[row.name]
            engines.append(entry)
        model_ids = [m for r in answered.values() for m in (r.model_ids or [])]
        created_at = {m: c for r in answered.values() for m, c in (r.model_created_at or {}).items()}
        health = HealthResponse(status="healthy", version=HEALTH_VERSION, timestamp=datetime.now().isoformat(),
                                active_training_clients=sum(r.active_training_clients or 0 for r in answered.values()),
                                engines=engines, model_ids=model_ids if show_models else None,
                                model_created_at=created_at if show_models else None)
        return _json_reply(200, health.model_dump())


# ------------------------------------------------------------ the SDK face

class KeyGate:
    """Refuses a request without a valid key from its headers; its body is discarded as it arrives. A route's
    dependency is too late for that: FastAPI reads the body a route declares before it runs the dependencies.
    An admitted request goes on under its canonical path, so that a route of the gateway's own matches each spelling
    that a forwarded one does."""

    def __init__(self, app: ASGIApp, decider: Decider) -> None:
        self._app = app
        self._decider = decider

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = routing.canonical_path(scope["raw_path"].decode("latin-1"))
            denied = self._decider.authorized(path, scope["headers"])
            if denied is not None:
                # answered after the body: uvicorn arms no keep-alive timer again once body bytes follow an answer
                while (message := await receive()).get("more_body", False):
                    pass
                if message["type"] == "http.request":   # else the client left
                    await _send_reply(send, _error(401, denied, path))
                return
            scope = {**scope, "path": path}
        await self._app(scope, receive, send)


def sdk_face(gateway: Gateway) -> FastAPI:
    """The FastAPI app of the SDK's routes."""
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.add_middleware(KeyGate, decider=gateway.decider)
    app.state.gateway = gateway
    store = gateway.store

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "status_code": exc.status_code, "path": request.url.path})

    @app.exception_handler(UnknownProject)
    async def unknown_project(request: Request, exc: UnknownProject):   # as Tinker answers an unknown project
        return _response(_error(404, str(exc), request.url.path))

    @app.exception_handler(RegistryUnavailable)
    async def registry_busy(request: Request, exc: RegistryUnavailable):   # a route that re-reads engines.db
        return _response(_error(503, f"engine registry busy: {exc}", request.url.path))

    @app.exception_handler(RequestValidationError)
    async def request_refused(request: Request, exc: RequestValidationError):
        return validation_refusal(exc)

    @app.exception_handler(RunNotFound)
    async def run_not_found(request: Request, exc: RunNotFound):
        return _response(_error(404, str(exc), request.url.path))

    @app.exception_handler(CheckpointError)
    async def checkpoint_error(request: Request, exc: CheckpointError):
        return _response(_error(exc.status_code, str(exc), request.url.path))

    @app.exception_handler(RecordsNotTakenOver)
    async def records_wait(request: Request, exc: RecordsNotTakenOver):
        return _response(_error(503, str(exc), request.url.path))

    @app.exception_handler(StateUnavailable)
    @app.exception_handler(StateRefused)
    async def state_error(request: Request, exc: Exception):
        return state_refusal(exc, request.url.path)

    add_record_routes(app, gateway.records, gateway.config.external_weights)

    @app.post("/api/v1/create_session", response_model=CreateSessionResponse)
    async def create_session(request: CreateSessionRequest):
        if request.project_id is not None:
            require_known_projects([request.project_id])
        # the SDK may send no metadata; the session reads back {} (its dict shape), as before the split
        session_id = store.create_session(request.tags, request.user_metadata or {}, request.sdk_version,  # no metadata reads back {}
                                          request.display_name)
        return CreateSessionResponse(session_id=session_id, info_message=None, warning_message=None, error_message=None)

    @app.post("/api/v1/session_heartbeat", response_model=SessionHeartbeatResponse)
    async def session_heartbeat(request: SessionHeartbeatRequest):
        touched = store.touch(request.session_id)
        if touched is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {request.session_id}")
        if touched is False:   # the SDK stops its heartbeat loop on 410
            session = store.get_session(request.session_id)
            if session is None:   # finished, then reaped between the two reads
                raise HTTPException(status_code=404, detail=f"Session not found: {request.session_id}")
            raise HTTPException(status_code=410, detail=session.finished_message())
        return SessionHeartbeatResponse()

    @app.post("/api/v1/create_sampling_session", response_model=CreateSamplingSessionResponse)
    async def create_sampling_session(request: CreateSamplingSessionRequest):
        """A sampler names its owning model: a tinker:// model_path does, through the engine that
        holds the checkpoint. A bare base_model is a base-model sampler when the engine serves that
        base model; the engine's verdict (400 when it does not) is the answer."""
        inactive = gateway.decider.inactive_session(request.session_id)
        if inactive is not None:
            raise HTTPException(status_code=inactive.status, detail=inactive.message)
        if not request.model_path and not request.base_model:
            raise HTTPException(status_code=400, detail="Provide sampling_session_id or a tinker:// model_path")
        model_id = routing.model_of_path(request.model_path) if request.model_path else None
        found = (gateway.decider.engine_of_model(model_id) if model_id is not None
                 else gateway.decider.base_model_engine(request.base_model) if not request.model_path
                 else Reject(404, f"model_path {request.model_path!r} names no model"))
        if isinstance(found, Reject):
            raise HTTPException(status_code=found.status, detail=found.message)
        engine = found
        if not request.model_path and not engine.base_model_sampling:
            raise HTTPException(status_code=400, detail=BASE_MODEL_SAMPLING_UNSUPPORTED)
        ask = {"model_path": request.model_path} if request.model_path else {"base_model": request.base_model}
        try:
            resp = await gateway.engine_call(engine, "POST", "/api/v1/resolve_sampler_target", ask)
        except EngineUnreachable as exc:
            raise HTTPException(status_code=503, detail=f"engine {engine.name} unreachable: {exc}") from exc
        if resp.status != 200:   # the engine's verdict on the path: 404 unknown, 425 still saving, 400 malformed, 410 its model failed
            return Response(content=resp.body, status_code=resp.status, headers=_str_headers(resp.headers))
        target = ResolveSamplerTargetResponse.model_validate(orjson.loads(resp.body))   # the engine's reply, checked once here
        if request.base_model and request.base_model != target.base_model:
            raise HTTPException(status_code=400, detail=f"base_model {request.base_model!r} is not the model's ({target.base_model!r})")
        sampling_session_id = f"{request.session_id}_{request.sampling_session_seq_id}_{uuid.uuid4().hex[:8]}"
        sampler = store.add_sampler(sampling_session_id, request.session_id, target.model_id,
                                    target.base_model, request.model_path, target.pinned_version)
        gateway.samplers.put(sampler)
        logger.info("Created sampling session %s (parent=%s, model=%s, pinned=%s)",
                    sampling_session_id, request.session_id, target.model_id, target.pinned_version)
        return CreateSamplingSessionResponse(sampling_session_id=sampling_session_id)

    @app.post("/api/v1/join_sampling_session", response_model=JoinSamplingSessionResponse)
    async def join_sampling_session(request: JoinSamplingSessionRequest):
        """A client id for a new client (unpickled SamplingClient) of an existing sampling session:
        the creator is 0; joiners get 1, 2, ... and put their seq_ids in the block 1e9 * client id."""
        counter = store.join(request.sampling_session_id)
        if counter is None:
            raise HTTPException(status_code=404, detail=f"Sampling session not found: {request.sampling_session_id}")
        return JoinSamplingSessionResponse(client_counter=counter)

    @app.post("/api/v1/sessions/{session_id}/finish", response_model=FinishSessionResponse)
    async def finish_session(session_id: str, request: FinishSessionRequest):
        """First-wins; models and samplers are untouched: the reaper frees them once heartbeats stop."""
        session = store.finish(session_id, request.reason.type, request.detail)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        assert session.finished_at is not None and session.finish_reason is not None
        return FinishSessionResponse(session_id=session_id, reason=session.finish_reason, detail=session.finish_detail,
                                     finished_at=session.finished_at)

    @app.get("/api/v1/sessions", response_model=ListSessionsResponse)
    async def list_sessions(limit: int = Query(20, ge=1, le=MAX_PAGE_LIMIT),
                            offset: int = Query(0, ge=0, le=2**63 - 1)):   # SQLite's largest integer
        return ListSessionsResponse(sessions=store.list_sessions(limit, offset))

    @app.get("/api/v1/sessions/{session_id}", response_model=GetSessionResponse)
    async def get_session(session_id: str):
        session = store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return GetSessionResponse(training_run_ids=session.model_ids, sampler_ids=session.sampler_ids,
                                  user_metadata=str_metadata(session.user_metadata), display_name=session.display_name)

    @app.post("/api/v1/sessions/search", response_model=SessionSearchResponse)
    async def search_sessions(request: SessionSearchRequest):
        page, next_cursor = search(store.sessions_newest_first(), request)
        summaries = []
        for s in page:
            summaries.append(SessionSummary(
                session_id=s.session_id, created_at=s.created_at, owner=LOCAL_OWNER, project_id=DEFAULT_PROJECT,
                status=status_of(s), checkpoints_count=await gateway.records.checkpoint_count(s.model_ids),
                display_name=s.display_name, user_metadata=str_metadata(s.user_metadata)))
        return SessionSearchResponse(sessions=summaries, next_cursor=next_cursor)

    @app.get("/api/v1/samplers/{sampler_id}", response_model=GetSamplerResponse)
    async def get_sampler(sampler_id: str):
        sampler = gateway.samplers.lookup(sampler_id)
        if sampler is None:
            raise HTTPException(status_code=404, detail=f"Sampler not found: {sampler_id}")
        if sampler.base_model is None:
            raise HTTPException(status_code=500, detail=f"Sampler {sampler_id} was recorded without a base model")
        return GetSamplerResponse(sampler_id=sampler.sampler_id, base_model=sampler.base_model, model_path=sampler.model_path)

    @app.get("/api/v1/get_server_capabilities", response_model=ServerCapabilities)
    async def get_server_capabilities():
        """The models the registered engines declared, UP or DOWN, each listed only by the engine the table
        gives it; 503 while none is registered."""
        gateway.registry.refresh()
        rows = sorted(gateway.registry.rows(), key=lambda r: r.name)
        if not rows:
            raise HTTPException(status_code=503, detail="no engine registered")
        models: Dict[str, ModelInfo] = {}
        for row in rows:
            for m in row.supported_models:
                if gateway.engines is None or gateway.engines.engine_for_base_model(m["model_name"]) == row.name:
                    models.setdefault(m["model_name"], ModelInfo.model_validate(m))
        return ServerCapabilities(supported_models=list(models.values()), features=SERVER_FEATURES,
                                  version=CAPABILITIES_VERSION)

    @app.get("/health")
    @app.get("/api/v1/health")
    async def health(request: Request):
        return _response(await gateway.health(request.url.path, gateway.decider.key_valid(request.headers.raw)))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def forward_everything_else(path: str, request: Request):
        # as the SDK encoded them: FastAPI's `path` is decoded, and `request.url` re-splits a decoded `?` into a query
        raw_path, query = request.scope["raw_path"].decode("latin-1"), request.scope["query_string"]
        try:
            reply = await gateway.handle(request.method, raw_path, query,
                                         request.headers.raw, request.body, request.stream)
        except ClientDisconnect:
            return Response(status_code=499)   # nobody is left to read it
        except EngineUnreachable as exc:
            # the engine saw a cut-off body because the SDK left mid-stream: nobody is left to read it either
            if _caused_by(exc, ClientDisconnect):
                return Response(status_code=499)
            raise
        except RegistryUnavailable as exc:
            return _response(_error(503, f"engine registry busy: {exc}", raw_path))
        return _response(reply)

    return app


def _caused_by(exc: BaseException, kind: type) -> bool:
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, kind):
            return True
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return False


def _str_headers(headers: Headers) -> Dict[str, str]:
    return {k.decode("latin-1"): v.decode("latin-1") for k, v in headers}


def _response(reply: Reply) -> Response:
    return Response(content=reply.body, status_code=reply.status, headers=_str_headers(reply.headers))


# ------------------------------------------------------------ the control face

class EngineRegistration(BaseModel):
    """POST /engines/register: the row `RegisterClient` sends (engine/register.py)."""
    name: str
    backend: str
    gpus: Optional[List[StrictInt]]   # None: the engine did not state them
    socket: str
    pid: int
    base_model_sampling: StrictBool
    supported_models: List[ModelInfo]   # the engine's config.supported_models (get_server_capabilities)

    @field_validator("name")
    @classmethod
    def _id_safe(cls, name: str) -> str:
        """The name goes into every id the engine mints (`req_<engine>_<hex16>`), which the gateway parses back."""
        return valid_engine_name(name)


class SamplerCreated(BaseModel):
    """POST /engines/<name>/samplers: an ephemeral sampler an engine minted (`RegisterClient.sampler_created`)."""
    sampler_id: str
    model_id: str
    pinned_version: Optional[StrictInt]
    model_path: Optional[str]
    base_model: str   # a sampler without a base model is no sampler


async def _send_reply(send, reply: Reply) -> None:
    await send({"type": "http.response.start", "status": reply.status, "headers": reply.headers})
    await send({"type": "http.response.body", "body": reply.body})


def _engine_error(request: Request, status: int, message: str) -> Response:
    return _response(_error(status, message, request.scope["path"]))


def _refusal(engines: Optional[EnginesTable], row: EngineRegistration) -> Optional[str]:
    """Why the gateway does not admit `row`, or None. A second start of a name while one runs never gets here:
    its directory lock stops it first."""
    if engines is None:
        return None   # one engine of any name: Registry.register(alone=True) refuses a second UP name
    entry = engines.entry(row.name)
    if entry is None:
        return f"engine {row.name!r} is not in the engines table"
    if entry.backend != row.backend:
        return f"engine {row.name!r} runs {row.backend!r}; the table gives it {entry.backend!r}"
    if entry.gpus is not None and sorted(row.gpus or []) != sorted(entry.gpus):
        return f"engine {row.name!r} runs on GPUs {row.gpus}; the table gives it {list(entry.gpus)}"
    return None


def control_face(registry: Registry, engines: Optional[EnginesTable]) -> FastAPI:
    """register, heartbeat, unregister, list: what an engine needs from the registry and the engines table
    (`engines` None: TINKERCLOUD_ENGINES unset, one engine of any name)."""
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.exception_handler(RegistryUnavailable)
    async def registry_busy(request: Request, exc: RegistryUnavailable):
        return _engine_error(request, 503, f"engine registry busy: {exc}")

    @app.get("/engines")
    async def list_engines():
        now = time.time()
        return {"engines": [r.as_dict(now) for r in registry.rows()]}

    @app.post("/engines/register")
    async def register(row: EngineRegistration, request: Request):
        refusal = _refusal(engines, row)
        if refusal is not None:
            return _engine_error(request, 409, refusal)
        if engines is None:   # an engine whose socket refuses holds no name
            registry.mark_refusing_down()
        try:
            registry.register(**row.model_dump(), alone=engines is None)
        except RegistryConflict as exc:
            return _engine_error(request, 409, f"{exc} ({ENGINES_ENV} is unset)")
        return {"state": "UP"}

    @app.post("/engines/{name}/heartbeat")
    async def heartbeat(name: str, request: Request):
        if not registry.heartbeat(name):
            return _engine_error(request, 404, f"engine {name!r} is not registered")
        return {}

    @app.delete("/engines/{name}")
    async def unregister(name: str, socket: str, request: Request):
        if not registry.unregister(name, socket):
            return _engine_error(request, 404, f"engine {name!r} is not registered")
        return Response(status_code=204)

    return app


def gateway_control_face(registry: Registry, gateway: Gateway):
    """The control listener: the registration routes, and the two that write the gateway's store:
    `samplers` (an engine's ephemeral sampler, recorded before its future completes) and
    `models/<id>` (a create that failed: the row goes)."""
    app = control_face(registry, gateway.engines)

    def registered(engine: str) -> bool:
        """Whether `engine` is registered, re-reading the shared file on a miss: the engine may have
        registered through another worker since this one's last refresh."""
        if gateway.registry.get(engine) is None:
            gateway.registry.refresh()
        return gateway.registry.get(engine) is not None

    @app.post("/engines/{engine}/samplers")
    async def sampler_created(engine: str, sampler: SamplerCreated, request: Request):
        """The gateway records the sampler under its model's session so sampling requests can name it."""
        if not registered(engine):
            return _engine_error(request, 404, f"engine {engine!r} is not registered")
        session_id = gateway.store.session_of_model(sampler.model_id)
        if session_id is None:
            return _engine_error(request, 404, f"model {sampler.model_id!r} is not recorded under any session")
        row = gateway.store.add_sampler(sampler.sampler_id, session_id, sampler.model_id, sampler.base_model,
                                        sampler.model_path, sampler.pinned_version)
        gateway.samplers.put(row)
        return {"session_id": session_id}

    @app.delete("/engines/{engine}/models/{model_id}")
    async def model_failed(engine: str, model_id: str, request: Request):
        """A create the gateway recorded for this engine failed there: the row goes. Only the engine
        the row names drops it; a row with no engine (written before the column existed) waits for the reaper."""
        if not registered(engine):
            return _engine_error(request, 404, f"engine {engine!r} is not registered")
        if gateway.store.engine_of_model(model_id) != engine or not gateway.store.remove_model(model_id):
            return _engine_error(request, 404, f"model {model_id!r} is not recorded on engine {engine!r}")
        return Response(status_code=204)

    async def keyed(scope, receive, send) -> None:
        # an engine holds the same API key as its SDK clients; without it nobody registers,
        # unregisters or records anything here, whatever the socket's permissions
        if not gateway.decider.key_valid(scope["headers"]):
            await _send_reply(send, _error(401, "an engine request needs the API key", scope["path"]))
            return
        await app(scope, receive, send)
    return keyed


# ------------------------------------------------------------ the two faces over one gateway

class Faces(NamedTuple):
    """The two apps over one `Gateway`: `sdk` for the TCP listener, `control` for the unix control socket. Neither
    starts or stops `gateway`; whoever serves them does (`serve.py`)."""
    sdk: FastAPI
    control: Callable
    gateway: Gateway


class GatewayRefused(RuntimeError):
    """What an earlier release left under METADATA_DIR belongs to no one engine of several."""


def open_shared(config: TrainingConfig) -> Tuple[Registry, SessionStore]:
    """The registry and the session store every worker shares: `engines.db` and its sibling
    `sessions.db` under METADATA_DIR, the directory made if missing. GatewayRefused with two or more engines
    while an earlier release's engine files sit at METADATA_DIR or the store holds models with no engine: a
    one-engine deployment gives them to its engine (EngineDir, `Gateway`), and this one cannot tell whose they are."""
    config.storage.metadata_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(config.storage.metadata_dir / "engines.db")
    try:
        store = SessionStore(config.storage.metadata_dir / "sessions.db")
    except BaseException:
        registry.close()
        raise
    if not config.one_engine():
        legacy = config.storage.legacy_engine_files()
        unassigned = store.unassigned_models()
        if legacy or unassigned:
            store.close()
            registry.close()
            if legacy:
                raise GatewayRefused(f"{ENGINES_ENV} lists several engines and an earlier release's engine files "
                                     f"belong to no one of them: {', '.join(str(p) for p in legacy)}")
            raise GatewayRefused(f"{ENGINES_ENV} lists several engines and {len(unassigned)} model(s) an earlier "
                                 f"release recorded name no engine: {', '.join(unassigned[:5])}")
    return registry, store


def build_faces(config: TrainingConfig, registry: Optional[Registry] = None, store: Optional[SessionStore] = None) -> Faces:
    """The gateway over the given registry and store, or over the shared files (`open_shared`). A store
    not given beside a given registry lives where it lives: in memory beside an in-memory registry,
    else `sessions.db` beside the registry's file."""
    if registry is None:
        if store is not None:
            raise ValueError("a store without its registry: pass both, or neither for the shared files")
        registry, store = open_shared(config)
    elif store is None:
        store = SessionStore(None if registry.path is None else registry.path.parent / "sessions.db")
    gateway = Gateway(config, registry, store)
    return Faces(sdk_face(gateway), gateway_control_face(registry, gateway), gateway)
