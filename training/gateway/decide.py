"""The routing decision: pure CPU, returns a destination or a status, never bytes.

`Decider.authorized` checks the API key from the headers alone, before the body is read. `Decider.decide`
runs after it and checks no key: it reads the id the request carries (path, query, JSON field or
field 1 of the proto skeleton, a zstd body's decompressed start), the sampler cache, the
registry and the engines table, and answers with a `Route` (the engine, the headers to add,
what to record) or a `Reject` (a status and a message). It awaits the state server alone: it reads it
for a session on `create_model` and a create-via-load, for a create-via-load id's engine on
every request that carries one, and for a sampler on a cache miss; it re-reads the registry
when the engine an id names is missing or DOWN, and, with the table unset, before it names a DOWN
engine for an id that names none.
"""
from dataclasses import dataclass
from typing import AbstractSet, List, Optional, Tuple, Union

from pydantic import ValidationError

from ..models.requests import CreateModelRequest, LoadWeightsRequest
from ..config import EnginesTable, one_engine
from ..state.sessions import Sampler, SessionStore
from ..storage.futures import FuturesStorage
from ..utils.auth import key_matches
from ..utils.helpers import (BASE_MODEL_HEADER, BASE_MODEL_SAMPLING_UNSUPPORTED, MODEL_ID_HEADER, PINNED_VERSION_HEADER,
                             base_model_to_header, create_via_load_id, engine_name_of, is_create_via_load_id, mint_id)
from . import routing
from .records import Keeper
from .registry import EngineRow, Registry
from .sampler_cache import SamplerCache

Headers = List[Tuple[bytes, bytes]]

PUBLIC_PATHS = frozenset({
    "/health", "/api/v1/health", "/api/v1/healthz",
    "/api/v1/client/config", "/api/v1/client/dynamic_config", "/api/v1/telemetry",
})
PUBLIC_PREFIXES = ("/api/v1/external_weights/",)   # signed URLs carry their own token
CREATE_MODEL = "/api/v1/create_model"
MODEL_SEQUENCE_CONFLICT = "model_seq_id {} is already used by another create"
LOAD_WEIGHTS = "/api/v1/load_weights"
SAMPLE_OPS = frozenset({"/api/v1/asample", "/api/v1/sample", "/api/v1/create_sampling_client"})
RETRIEVE_FUTURES = "/api/v1/retrieve_futures"
DROP_MODEL_OPS = frozenset({"/api/v1/delete_model", "/api/v1/unload_model"})
# over every engine's futures: with a table of two engines or more, one engine's answer would miss the others',
# whether or not the others have registered
CROSS_ENGINE_ROUTES = frozenset({"/api/v1/cleanup_futures"})
_MODEL_ID_HEADER = MODEL_ID_HEADER.lower().encode()
_PINNED_HEADER = PINNED_VERSION_HEADER.lower().encode()
_BASE_MODEL_HEADER = BASE_MODEL_HEADER.lower().encode()


@dataclass(frozen=True)
class ModelRecord:
    """A model to record at submit: the engine that gets it, the session that owns it."""
    model_id: str
    session_id: str
    model_seq_id: int
    base_model: Optional[str]   # None: a create-via-load that names none (the checkpoint's)
    create_hash: Optional[str] = None   # create-via-load compares its body on the engine


@dataclass(frozen=True)
class Route:
    engine: EngineRow
    add_headers: Headers
    record: Optional[ModelRecord] = None
    drop_model: Optional[str] = None   # a delete or unload: the model's row goes once the engine has answered


@dataclass(frozen=True)
class Reject:
    status: int
    message: str
    checkpoints_of: Optional[str] = None   # the run whose checkpoint an op names, whose engine is not up


def _header(headers: Headers, name: bytes) -> bytes:
    for k, v in headers:
        if k.lower() == name:
            return v
    return b""


class Decider:
    def __init__(self, keys: Optional[AbstractSet[str]], key_header: str, registry: Registry,
                 engines: Optional[EnginesTable], samplers: SamplerCache, sessions: SessionStore) -> None:
        self._engines = engines                        # None: TINKERCLOUD_ENGINES unset, one engine of any name
        self._keys = keys                              # None: auth disabled
        self._key_header = key_header.lower().encode()
        self._registry = registry
        self._samplers = samplers
        self._sessions = sessions

    def authorized(self, path: str, headers: Headers) -> Optional[str]:
        """None when the request may pass; else the 401 message."""
        if self._keys is None or path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES):
            return None
        key = _header(headers, self._key_header).decode("latin-1")
        if not key:
            return f"Missing API key (provide via {self._key_header.decode()} header)"
        if not key_matches(key, self._keys):
            return "Invalid API key"
        return None

    def key_valid(self, headers: Headers) -> bool:
        """True when auth is off or the request carries one of the keys; no path is exempt."""
        return self._keys is None or key_matches(_header(headers, self._key_header).decode("latin-1"), self._keys)

    async def decide(self, path: str, query: bytes, headers: Headers, body: Optional[bytes],
                     keeper: Optional[Keeper] = None) -> Union[Route, Reject]:
        """The request has passed `authorized`. `path` is `routing.canonical_path`'s. `body` is the whole body when
        `routing.reads_body(path)`, else None (it streams past the decision). `keeper`: who has the checkpoints of a
        `Reject.checkpoints_of` now."""
        if not _header(headers, b"host"):
            return Reject(400, "a Host header is required")
        content_type = _header(headers, b"content-type")
        content_encoding = _header(headers, b"content-encoding")
        doc = routing.json_doc(content_type, content_encoding, body) if body is not None and routing.reads_body(path) else None
        if path == CREATE_MODEL and doc is not None:
            create = await self._create_model(doc)
            if create is not None:
                return create
        target = await self._target(path, query, content_type, content_encoding, body, doc, keeper)
        if isinstance(target, Reject):
            return target
        engine, add = target
        if doc is None:
            return Route(engine, add)
        # `doc` is the SDK's body as sent; what a missing key means is each branch's to say
        if path == LOAD_WEIGHTS and "session_id" in doc:
            return await self._create_via_load(engine, doc)
        if path in DROP_MODEL_OPS:
            model_id = doc.get("model_id")   # absent: the engine's 422, and no row is named
            return Route(engine, add, drop_model=model_id if isinstance(model_id, str) else None)
        return Route(engine, add)

    async def model_engine_name(self, model_id: str) -> Optional[str]:
        """The engine `model_id` lives on: the one its id names, or for a create-via-load id the one recorded
        at submit; else, in a one-engine deployment, that engine (a model an earlier release made or dropped
        has an id that names none and may have no record); None otherwise."""
        name = engine_name_of(model_id)
        if name is None and is_create_via_load_id(model_id):
            name = await self._sessions.engine_of_model(model_id)
        if name is None and one_engine(self._engines):
            name = self._only_engine_name()
        return name

    async def engine_of_model(self, model_id: str, for_checkpoint: bool = False) -> Union[EngineRow, Reject]:
        """The UP engine that holds `model_id`; `for_checkpoint` as in `_model_engine`."""
        checkpoints_of = model_id if for_checkpoint else None
        name = await self.model_engine_name(model_id)
        if name is None:
            if one_engine(self._engines):   # the table is unset and no engine is registered
                return Reject(503, "no engine registered", checkpoints_of)
            return Reject(404, f"model {model_id!r} names no engine and is not recorded", checkpoints_of)
        engine = self._model_engine(name, model_id, for_checkpoint)
        if isinstance(engine, Reject) and not self._registry.rows():   # the name may be the table's one engine, a guess
            return Reject(503, "no engine registered", checkpoints_of)
        return engine

    def _only_engine_name(self) -> Optional[str]:
        """The one engine's name: the table's entry, or with the table unset the one UP (registration admits one
        UP name then; DOWN rows of other names stay), else the first DOWN row by name; None while none is."""
        if self._engines is not None:
            return self._engines.entries[0].name
        if self._registry.first_up() is None:
            self._registry.refresh()   # another worker may hold the registration
        rows = self._registry.rows()
        return min(rows, key=lambda r: (not r.up, r.name)).name if rows else None

    def current_row(self, name: str) -> Optional[EngineRow]:
        """`name`'s registration, re-read from engines.db when this worker's copy has none or has it DOWN: another
        worker may have taken a registration since this one's last refresh. RegistryUnavailable when busy."""
        engine = self._registry.get(name)
        if engine is None or not engine.up:
            self._registry.refresh()
            engine = self._registry.get(name)
        return engine

    def _model_engine(self, name: str, id_: str, for_checkpoint: bool) -> Union[EngineRow, Reject]:
        """The UP engine `name`. A model or a future went with its engine's process: 404 while it is not up. A
        checkpoint did not (`for_checkpoint`): `Reject.checkpoints_of`, since the records say who has it now. A
        model's op is 503 while no engine is registered at all: one that is up registers again when its row was lost."""
        engine = self.current_row(name)   # read again before a 404, which is final for the SDK
        if engine is not None and engine.up:
            return engine
        checkpoints_of = id_ if for_checkpoint else None
        if not for_checkpoint and not self._registry.rows():
            return Reject(503, "no engine registered")
        if engine is None:
            return Reject(404, f"no engine named {name!r} is registered for id {id_!r}", checkpoints_of)
        return Reject(404, f"engine {name!r} is down: {id_!r} went with it", checkpoints_of)

    def _kept_by(self, keeper: Keeper, run_id: str, creates: bool, named: Optional[str]) -> Union[EngineRow, Reject]:
        """The engine for an op on a checkpoint of `run_id`, whose id or session names engine `named`: the one that keeps
        it, and 503, which the SDK retries, until that one is up. A load that `creates` a model from one that was taken
        over needs an engine that serves the base model; any engine reads the files. `named` is None where the engine that
        made the run is unknown: with a table the base model finds it too, and without one no engine is registered."""
        taken_over = keeper.engine != named and (named is not None or self._engines is not None)
        if creates and taken_over and keeper.base_model is not None:   # None: the keeper refuses the load
            return self.base_model_engine(keeper.base_model)
        engine = self.current_row(keeper.engine)
        if engine is None or not engine.up:
            return Reject(503, f"engine {keeper.engine!r}, which holds the checkpoints of {run_id!r}, is not up")
        return engine

    def base_model_engine(self, base_model: str) -> Union[EngineRow, Reject]:
        """The engine the engines table gives `base_model`, or with no table the one registered engine: 400 for a
        base model no engine serves, 503 while its engine is not registered or DOWN."""
        name = self._base_model_engine_name(base_model)
        if isinstance(name, Reject):
            return name
        engine = self.current_row(name)
        if engine is None or not engine.up:
            return Reject(503, f"engine {name!r}, which serves {base_model!r}, is not up")
        return engine

    def _base_model_engine_name(self, base_model: str) -> Union[str, Reject]:
        if self._engines is None:
            name = self._only_engine_name()
            return name if name is not None else Reject(503, "no engine registered")
        name = self._engines.engine_for_base_model(base_model)
        return Reject(400, f"base model {base_model!r} is not served here") if name is None else name

    async def _target(self, path: str, query: bytes, content_type: bytes, content_encoding: bytes, body: Optional[bytes],
                      doc: Optional[dict], keeper: Optional[Keeper]) -> Union[Tuple[EngineRow, Headers], Reject]:
        """The engine a request goes to and the headers the gateway adds, or the gateway's own answer."""
        found = routing.routed_id(path, query, content_type, content_encoding, body, doc)
        if found is not None:
            id_, name = found
            # a load into a model is decided by its model_id; one that creates its model, by the checkpoint's path
            for_checkpoint = routing.CHECKPOINT_OP.match(path) is not None or (
                path == LOAD_WEIGHTS and doc is not None and not isinstance(doc.get("model_id"), str))
            if for_checkpoint and keeper is not None:
                engine = self._kept_by(keeper, id_, path == LOAD_WEIGHTS, name or await self.model_engine_name(id_))
            else:
                engine = (self._model_engine(name, id_, for_checkpoint) if name is not None
                          else await self.engine_of_model(id_, for_checkpoint))
            return engine if isinstance(engine, Reject) else (engine, [])
        if doc is not None and path in SAMPLE_OPS:
            sid = doc.get("sampling_session_id")   # absent: model_path (named above) or base_model
            if isinstance(sid, str) and sid:
                return await self._sampling(sid)
            base_model = doc.get("base_model")
            if isinstance(base_model, str):
                engine = self.base_model_engine(base_model)
                return engine if isinstance(engine, Reject) else (engine, [])
        if doc is not None and path == RETRIEVE_FUTURES:
            target = doc.get("target")   # absent: the engine's 422
            sid = target.get("sampling_session_id") if isinstance(target, dict) else None   # absent: the engine's 422
            if isinstance(sid, str):
                sampled = await self._sampling(sid)
                return sampled if isinstance(sampled, Reject) else (sampled[0], [])
        if doc is not None and (path == CREATE_MODEL or (path == LOAD_WEIGHTS and "session_id" in doc)) \
                and isinstance(doc.get("base_model"), str):
            engine = self.base_model_engine(doc["base_model"])
            return engine if isinstance(engine, Reject) else (engine, [])
        if path in CROSS_ENGINE_ROUTES and not one_engine(self._engines):
            return Reject(501, f"{path} is not served while two or more engines are registered in the engines "
                                f"table: one engine's answer would miss the others' futures")
        engine = self._registry.first_up()
        if engine is None:
            return Reject(503, "no engine registered" if not self._registry.rows() else "no engine is up")
        return engine, []

    async def _sampling(self, sid: str) -> Union[Tuple[EngineRow, Headers], Reject]:
        """A sampler names its model and the version it pinned; both travel as headers, to the model's
        engine. A base-model sampler (no model) names its base model, served by the engine the table gives it."""
        sampler = await self._samplers.lookup(sid)
        if sampler is None:
            return Reject(404, f"Unknown sampling_session_id: {sid}")
        if not sampler.model_id:   # a base-model sampler: served only by an engine that declared it
            engine = self.base_model_engine(sampler.base_model)
            if isinstance(engine, Reject):
                return engine
            if not engine.base_model_sampling:
                return Reject(400, BASE_MODEL_SAMPLING_UNSUPPORTED)
            return engine, [(_BASE_MODEL_HEADER, base_model_to_header(sampler.base_model))]
        engine = await (self._loaded_model_engine(sampler) if is_create_via_load_id(sampler.model_id)
                        else self.engine_of_model(sampler.model_id))
        if isinstance(engine, Reject):
            return engine
        add: Headers = [(_MODEL_ID_HEADER, sampler.model_id.encode())]
        if sampler.pinned_version is not None:
            add.append((_PINNED_HEADER, str(sampler.pinned_version).encode()))
        return engine, add

    async def _loaded_model_engine(self, sampler: Sampler) -> Union[EngineRow, Reject]:
        """The engine of a sampler whose model's id names none: the start its record names, with no call to the state server
        while that one is up. A model leaves a running engine only by a delete, which ends its samplers there. When the
        start has ended the sampler follows its model; its record changes, so that every worker sends a sample and the
        poll for it to one engine."""
        assert sampler.model_id is not None  # the caller read it
        engine = self._registry.up_start(sampler.engine_start)
        if engine is not None:
            return engine
        found = await self.engine_of_model(sampler.model_id)
        if isinstance(found, Reject):
            return found
        bound = await self._sessions.bind_sampler(sampler, found.start)
        if bound is None:
            return Reject(404, f"Unknown sampling_session_id: {sampler.sampler_id}")
        self._samplers.put(bound)
        return self._registry.up_start(bound.engine_start) or found

    async def inactive_session(self, session_id: str) -> Optional[Reject]:
        """Why `session_id` takes no new model or sampler: unknown 404, finished 410; None when it takes one."""
        session = await self._sessions.get_session(session_id)
        if session is None:
            return Reject(404, f"Session not found: {session_id}")
        if session.finished_at is not None:
            return Reject(410, session.finished_message())
        return None

    async def _create_model(self, doc: dict) -> Optional[Union[Route, Reject]]:
        """Resolve an existing sequence before choosing an engine for a new create. An invalid body
        has no reservation; let the usual route carry it to the engine's request validation."""
        try:
            req = CreateModelRequest.model_validate(doc)
        except ValidationError:
            return None
        rejected = await self.inactive_session(req.session_id)
        if rejected is not None:
            return rejected
        create_hash = FuturesStorage.payload_hash(req.model_dump())
        held = await self._sessions.model_at_sequence(req.session_id, req.model_seq_id)
        if held is not None:
            model_id, held_hash = held
            if held_hash != create_hash:
                return Reject(409, MODEL_SEQUENCE_CONFLICT.format(req.model_seq_id))
            name = engine_name_of(model_id)
            if name is None:
                raise RuntimeError(f"Reserved create_model ID {model_id!r} names no engine")
            engine = self.current_row(name)
            if engine is None or not engine.up:
                return Reject(503, f"engine {name!r}, which took model_seq_id {req.model_seq_id}, is not up")
        else:
            target = self.base_model_engine(req.base_model)
            if isinstance(target, Reject):
                return target
            engine = target
            model_id = mint_id("model", engine.name, key=create_via_load_id(req.session_id, req.model_seq_id).encode())
        return Route(engine, [(_MODEL_ID_HEADER, model_id.encode())],
                     record=ModelRecord(model_id, req.session_id, req.model_seq_id, req.base_model, create_hash))

    async def _create_via_load(self, engine: EngineRow, doc: dict) -> Union[Route, Reject]:
        """A load addressed by session creates its model: the SDK derives the id
        `{session_id}:train:{model_seq_id}` and the gateway records it under that id.
        A body that fails LoadWeightsRequest is the engine's 400 or 422 and records nothing."""
        try:
            req = LoadWeightsRequest.model_validate(doc)
            creates = req.creates()
        except (ValidationError, ValueError):
            return Route(engine, [])
        if not creates:
            return Route(engine, [])
        assert req.session_id is not None and req.model_seq_id is not None  # creates() checked both
        rejected = await self.inactive_session(req.session_id)
        if rejected is not None:
            return rejected
        if req.base_model is not None:   # None: the checkpoint's own base model, which its engine serves
            serving = self._base_model_engine_name(req.base_model)
            if isinstance(serving, Reject):
                return serving
            if serving != engine.name:
                return Reject(400, f"base model {req.base_model!r} is served by engine {serving!r}; the checkpoint "
                                   f"{req.path!r} is on engine {engine.name!r}")
        model_id = create_via_load_id(req.session_id, req.model_seq_id)
        return Route(engine, [], record=ModelRecord(model_id, req.session_id, req.model_seq_id, req.base_model))
