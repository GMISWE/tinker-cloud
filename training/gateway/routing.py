"""Which engine a request names, read from the id in its path, query or body."""
import json
import re
from typing import Any, Iterator, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote

import orjson
import zstandard
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError

from ..utils.helpers import engine_name_of, is_create_via_load_id

# the ops whose JSON body carries model_id, request_id, or a tinker:// path that starts with a model id
# (proto bodies carry model_id in field 1)
BODY_ID_OPS = frozenset({
    "/api/v1/forward", "/api/v1/forward_backward", "/api/v1/optim_step",
    "/api/v1/save_weights", "/api/v1/save_weights_for_sampler", "/api/v1/save_weights_external",
    "/api/v1/load_weights", "/api/v1/delete_model", "/api/v1/unload_model", "/api/v1/get_info",
    "/api/v1/retrieve_future", "/api/v1/cancel_future",
    "/api/v1/create_sampling_client", "/api/v1/resolve_sampler_target", "/api/v1/asample", "/api/v1/sample",
})
# bodies the decision opens for a field other than an id: the session a create names, the sampler a poll names
DECIDE_BODY_OPS = frozenset({"/api/v1/create_model", "/api/v1/retrieve_futures"})
# the ops an engine does on a checkpoint, which outlives the engine's process
CHECKPOINT_OP = re.compile(r"^/api/v1/training_runs/[^/]+/checkpoints/")
_TINKER_URI = re.compile(r"^tinker://([^/]+)/")
# the request fields that hold an id or a tinker:// URI; tests/unit/gateway/test_routing_table.py pins
# this and BODY_ID_OPS to the request models behind the engine's routes
ID_FIELDS = ("model_id", "request_id", "model_path", "path")
PATH_ID = re.compile(r"^/api/v1/(?:retrieve_future|training_runs)/([^/?]+)")
# spelled as training/proto spells it: the gateway imports nothing from that package
# (tests/unit/gateway/test_imports.py), and an ASGI header value is bytes
PROTO_CONTENT_TYPE = b"application/x-protobuf"


def _skeleton_class() -> Any:
    """A message type declaring only field 1 (model_id) of the forward/forward_backward request: parsing it skips the token arrays."""
    fdp = descriptor_pb2.FileDescriptorProto(name="route.proto", package="route", syntax="proto3")
    msg = fdp.message_type.add(name="ModelRoute")
    msg.field.add(name="model_id", number=1, type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
                  label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("route.ModelRoute"))


_ModelRoute = _skeleton_class()


def reads_body(path: str) -> bool:
    """True when the decision needs the whole body (an id, a session or a sampler is inside it)."""
    return path in BODY_ID_OPS or path in DECIDE_BODY_OPS


def _named(id_: Any) -> Optional[Tuple[str, str]]:
    """(id, engine) when `id_` is an id that names an engine; a tinker:// path names the model it starts with."""
    if not isinstance(id_, str):
        return None
    m = _TINKER_URI.match(id_)
    if m:
        id_ = m.group(1)
    name = engine_name_of(id_)
    return (id_, name) if name else None


def model_of_path(path: str) -> Optional[str]:
    """The model id a tinker:// path starts with; None for another kind of path."""
    m = _TINKER_URI.match(path)
    return m.group(1) if m else None


# how much of a zstd body is decompressed to read its model_id; the id is field 1, which a protobuf
# serializer writes first, and an id is a few dozen bytes
_ZSTD_PREFIX_BYTES = 64 << 10


def _zstd_proto_model_id(body: bytes) -> Iterator[str]:
    """The model_id (field 1) of a zstd-compressed proto body, read from the start of its decompressed bytes
    only; nothing when they do not start with field 1 or do not decode (the engine answers those)."""
    try:
        with zstandard.ZstdDecompressor().stream_reader(body) as reader:
            head = reader.read(_ZSTD_PREFIX_BYTES)
    except zstandard.ZstdError:
        return
    if not head or head[0] != 0x0A:   # field 1, length-delimited
        return
    length, shift, i = 0, 0, 1
    while i < len(head) and shift < 64:
        b = head[i]
        length |= (b & 0x7F) << shift
        i += 1
        if not b & 0x80:
            break
        shift += 7
    else:
        return
    if i + length > len(head):
        return
    try:
        yield head[i:i + length].decode()
    except UnicodeDecodeError:
        return


def json_doc(content_type: bytes, content_encoding: bytes, body: bytes) -> Optional[dict]:
    """The body as a JSON object. None when the gateway does not open it: a proto or compressed body, one `json` cannot
    read, or one holding a lone surrogate."""
    if content_encoding or content_type.startswith(PROTO_CONTENT_TYPE):
        return None
    try:
        doc = orjson.loads(body)
    except orjson.JSONDecodeError:
        # the engine parses with `json`, which also takes NaN and Infinity: a create it takes and the gateway did
        # not open would make a model with no row, which the reaper frees
        try:
            doc = json.loads(body)
            # a lone surrogate stays unopened: it cannot be encoded, so the gateway can look up and store nothing by it
            json.dumps(doc, ensure_ascii=False).encode()
        except (ValueError, RecursionError):
            return None
    return doc if isinstance(doc, dict) else None


def _carried(path: str, query: bytes, content_type: bytes, content_encoding: bytes,
             body: Optional[bytes], doc: Optional[dict]) -> Iterator[str]:
    """The ids a request carries, in the order they are read: path (already `canonical_path`'s, decoded), query,
    proto field 1, JSON fields."""
    m = PATH_ID.match(path)
    if m:
        yield m.group(1)
        return
    if path == "/api/v1/get_tokenizer":
        yield from parse_qs(query.decode()).get("model_id", [])[:1]
        return
    if body is None or path not in BODY_ID_OPS:
        return
    if content_encoding:
        if content_encoding == b"zstd" and content_type.startswith(PROTO_CONTENT_TYPE):
            yield from _zstd_proto_model_id(body)
        return   # another encoding is not opened here; the engine decodes it or refuses it
    if content_type.startswith(PROTO_CONTENT_TYPE):
        route = _ModelRoute()
        try:
            route.ParseFromString(body)
        except DecodeError:
            return   # the engine rejects it with 422
        yield route.model_id
        return
    if doc is None:   # no parsed body handed in (a direct caller); from decide, None means json_doc refused it and refuses again
        doc = json_doc(content_type, content_encoding, body)
        if doc is None:
            return
    for field in ID_FIELDS:
        value = doc.get(field)
        if isinstance(value, str):
            yield value


def canonical_path(raw_path: str) -> str:
    """The path the engine routes on: percent-decoded (Starlette matches the decoded path, so `training%5Fruns`
    is `training_runs` to it) and without trailing slashes (it redirects `/x/` to `/x`). Every decision here
    matches a path exactly, so one taken on another spelling would send a request where its path does not."""
    return unquote(raw_path).rstrip("/") or "/"


def wire_path(path: str) -> str:
    """`canonical_path`'s result encoded for the request line: a decoded `?`, `#` or `%` stays in the path, and
    the engine decodes it back to `path`."""
    return quote(path, safe="/:@!$&'()*+,;=~")


def routed_id(path: str, query: bytes, content_type: bytes, content_encoding: bytes,
              body: Optional[bytes], doc: Optional[dict] = None) -> Optional[Tuple[str, Optional[str]]]:
    """The first id the request carries that decides its engine, in `_carried`'s order: (id, engine name) for
    an id that names its engine, (model id, None) for a create-via-load model id (`{session}:train:{seq}`,
    whose engine is the gateway's record), None for neither. A tinker:// path stands for the model it starts
    with. `doc` is the body already parsed by `json_doc`, so a request is opened once."""
    for id_ in _carried(path, query, content_type, content_encoding, body, doc):
        named = _named(id_)
        if named:
            return named
        m = _TINKER_URI.match(id_)
        model_id = m.group(1) if m else id_
        if is_create_via_load_id(model_id):
            return model_id, None
    return None


def named_engine(path: str, query: bytes, content_type: bytes, content_encoding: bytes,
                 body: Optional[bytes], doc: Optional[dict] = None) -> Optional[Tuple[str, str]]:
    """(id, engine name) when the id that decides the request's engine (`routed_id`) names it; None otherwise
    (sessions, create_model, health, a create-via-load id, ids in another shape)."""
    found = routed_id(path, query, content_type, content_encoding, body, doc)
    return (found[0], found[1]) if found is not None and found[1] is not None else None
