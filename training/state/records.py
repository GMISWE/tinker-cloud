"""The durable records in the state server: training runs and checkpoints. This module alone knows their keys.

    run:{<run id>}             hash, one JSON value per field of the run
    runs                       sorted set of run ids by creation time
    checkpoints:{<model id>}   hash, "<kind>--<name>" -> the checkpoint's entry as JSON
    counter:{<model id>}       the last save number handed out
    steps:{<model id>}         hash, call id -> the save number it was given; gone a minute after the last call
    checkpoint_models          hash, model id -> the engine that writes its checkpoints
    trash:{<engine>}           sorted set of directories no entry names any more, by the time they were dropped
    imported                   hash, engine -> when its JSON records were taken over

The rules of a checkpoint live in `training.checkpoints`; here an entry is an opaque text, and `replace_entry` writes one
only where the text its caller read still stands.
"""
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

from tinkercloud_state_client import StateClient, StateUnavailable

Doc = Dict[str, Any]
Found = TypeVar("Found")
RUNS, MODELS, IMPORTED = b"runs", b"checkpoint_models", b"imported"

_UPDATE_RUN = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
redis.call('HSET', KEYS[1], unpack(ARGV))
return 1
"""

_SAVE_RUN = """
redis.call('DEL', KEYS[1])
redis.call('HSET', KEYS[1], unpack(ARGV, 3))
redis.call('ZADD', KEYS[2], ARGV[1], ARGV[2])
"""

_DELETE_RUN = """
if redis.call('HGET', KEYS[1], 'created_at') ~= ARGV[2] then return end
redis.call('DEL', KEYS[1])
redis.call('ZREM', KEYS[2], ARGV[1])
"""

_PAGE_OF_RUNS = """
local page = {redis.call('ZCARD', KEYS[1])}
for _, id in ipairs(redis.call('ZREVRANGE', KEYS[1], ARGV[1], ARGV[2])) do
  page[#page + 1] = redis.call('HGETALL', 'run:{' .. id .. '}')
end
return page
"""

# ARGV: the call's id
_NEXT_STEP = """
local given = redis.call('HGET', KEYS[2], ARGV[1])
if given then return tonumber(given) end
given = redis.call('INCR', KEYS[1])
redis.call('HSET', KEYS[2], ARGV[1], given)
redis.call('EXPIRE', KEYS[2], 60)
return given
"""

# ARGV: field, the text read ('' for none), the new text ('' removes), model, engine, now, directories to drop...
_REPLACE_ENTRY = """
local stands = redis.call('HGET', KEYS[1], ARGV[1]) or ''
if stands ~= ARGV[2] then return 0 end
if ARGV[3] == '' then
  redis.call('HDEL', KEYS[1], ARGV[1])
  if redis.call('EXISTS', KEYS[1]) == 0 then redis.call('HDEL', KEYS[2], ARGV[4]) end
else
  redis.call('HSET', KEYS[1], ARGV[1], ARGV[3])
  redis.call('HSET', KEYS[2], ARGV[4], ARGV[5])
end
for i = 7, #ARGV do redis.call('ZADD', KEYS[3], ARGV[6], ARGV[i]) end
return 1
"""

# ARGV: engine, now, then a JSON document {runs: [[id, score, [field, value, ...]]], entries: [[model, field, text]],
# counters: [[model, step]]}; every value in it is a string, so cjson changes none
_TAKE_OVER = """
if redis.call('HEXISTS', KEYS[1], ARGV[1]) == 1 then return 0 end
local docs = cjson.decode(ARGV[3])
for _, run in ipairs(docs.runs) do
  redis.call('HSET', 'run:{' .. run[1] .. '}', unpack(run[3]))
  redis.call('ZADD', 'runs', run[2], run[1])
end
for _, entry in ipairs(docs.entries) do
  redis.call('HSET', 'checkpoints:{' .. entry[1] .. '}', entry[2], entry[3])
  redis.call('HSET', 'checkpoint_models', entry[1], ARGV[1])
end
for _, counter in ipairs(docs.counters) do
  redis.call('SET', 'counter:{' .. counter[1] .. '}', counter[2])
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
return 1
"""

# ARGV: the engine that stopped, the one that writes its checkpoints from now on
_ADOPT = """
local owners, n = redis.call('HGETALL', KEYS[1]), 0
for i = 1, #owners, 2 do
  if owners[i + 1] == ARGV[1] then
    redis.call('HSET', KEYS[1], owners[i], ARGV[2])
    n = n + 1
  end
end
if redis.call('EXISTS', KEYS[2]) == 1 then
  redis.call('ZUNIONSTORE', KEYS[3], 2, KEYS[3], KEYS[2], 'AGGREGATE', 'MAX')
  redis.call('DEL', KEYS[2])
end
return n
"""


def _key(kind: str, owner: str) -> bytes:
    return f"{kind}:{{{owner}}}".encode()


def _score(created_at: str) -> str:
    """Microseconds, so that runs of one second keep their order; below 2**53, so a score holds it exactly."""
    at = datetime.fromisoformat(created_at)
    if at.tzinfo is None:   # an earlier release wrote UTC without saying so
        at = at.replace(tzinfo=timezone.utc)
    return str(round(at.timestamp() * 1_000_000))


def _fields(doc: Mapping[str, Any]) -> List[str]:
    return [text for name, value in doc.items() for text in (name, json.dumps(value))]


def _pairs(reply: Sequence[bytes]) -> Dict[str, bytes]:
    return {reply[i].decode(): reply[i + 1] for i in range(0, len(reply), 2)}


def _run(reply: Sequence[bytes]) -> Optional[Doc]:
    return {name: json.loads(value) for name, value in _pairs(reply).items()} or None


async def in_batches(ids: Sequence[str], read: Callable[[str], Awaitable[Found]]) -> Dict[str, Found]:
    """What `read` finds for each id. A thousand answers that arrive together hold the event loop for 50 ms."""
    found: Dict[str, Found] = {}
    for i in range(0, len(ids), 100):
        some = ids[i:i + 100]
        found.update(zip(some, await asyncio.gather(*map(read, some))))
    return found


class Records:
    """Raises the client's StateUnavailable and StateRefused; a write that raised StateUnavailable may have happened."""

    def __init__(self, state_url: Optional[str]) -> None:
        if state_url is None:   # the entry points refuse this first, with how to start one (require_state)
            raise ValueError("the records need a state server: TINKERCLOUD_STATE_URL is unset")
        self._url = state_url
        self._client: Optional[StateClient] = None

    async def _connected(self) -> StateClient:
        """Connects at the first call: a process that starts while the server is away serves what needs no record."""
        if self._client is None:
            self._client = await asyncio.to_thread(StateClient, self._url)   # it waits for an answer
        return self._client

    async def _script(self, source: str, keys: Sequence[bytes], args: Sequence[str]) -> Any:
        encoded = [a.encode() for a in args]
        return await self._sent(lambda client: client.execute_script(source, keys, encoded))

    async def _command(self, *args: bytes) -> Any:
        return await self._sent(lambda client: client.execute_command(*args))

    async def _sent(self, send: Callable[[StateClient], Awaitable[Any]]) -> Any:
        """Once more when the first got no answer: after a restart of the server, the first call on the old connection
        fails. The first may have been carried out, so each call here leaves the same state when it is made twice."""
        client = await self._connected()
        try:
            return await send(client)
        except StateUnavailable:
            return await send(client)

    # training runs -------------------------------------------------------------

    async def run(self, run_id: str) -> Optional[Doc]:
        return _run(await self._command(b"HGETALL", _key("run", run_id)))

    async def save_run(self, run_id: str, run: Doc) -> None:
        """Write a run whole; `created_at` places it in `page_of_runs`."""
        await self._script(_SAVE_RUN, [_key("run", run_id), RUNS],
                           [_score(run["created_at"]), run_id, *_fields({**run, "training_run_id": run_id})])

    async def delete_run(self, run: Doc) -> None:
        """Remove this run; a later one of the same id, told by `created_at`, stays."""
        run_id = run["training_run_id"]
        await self._script(_DELETE_RUN, [_key("run", run_id), RUNS], [run_id, json.dumps(run["created_at"])])

    async def update_run(self, run_id: str, fields: Doc) -> bool:
        """Change these fields of a run; False when there is no such run."""
        return bool(await self._script(_UPDATE_RUN, [_key("run", run_id)], _fields(fields)))

    async def page_of_runs(self, limit: int, offset: int) -> Tuple[List[Doc], int]:
        """Runs newest first, and how many there are."""
        total, *runs = await self._script(_PAGE_OF_RUNS, [RUNS], [str(offset), str(offset + limit - 1)])
        return [run for run in map(_run, runs) if run is not None], total

    # checkpoints ---------------------------------------------------------------

    async def entry(self, model_id: str, name: str) -> Optional[str]:
        text = await self._command(b"HGET", _key("checkpoints", model_id), name.encode())
        return None if text is None else text.decode()

    async def entries(self, model_id: str) -> Dict[str, str]:
        reply = await self._command(b"HGETALL", _key("checkpoints", model_id))
        return {name: text.decode() for name, text in _pairs(reply).items()}

    async def models(self, engine: Optional[str] = None) -> List[str]:
        """The models with a checkpoint entry: every engine's, or one's."""
        owners = _pairs(await self._command(b"HGETALL", MODELS))
        return sorted(m for m, owner in owners.items() if engine is None or owner.decode() == engine)

    async def writer(self, model_id: str) -> Optional[str]:
        """The engine that writes the model's checkpoints; None when it has none."""
        name = await self._command(b"HGET", MODELS, model_id.encode())
        return None if name is None else name.decode()

    async def all_entries(self, engine: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        return await in_batches(await self.models(engine), self.entries)

    async def replace_entry(self, model_id: str, name: str, read: Optional[str], new: Optional[str], *,
                            engine: str, drop: Sequence[str] = ()) -> bool:
        """Write `new` (None removes the entry) and put the directories of `drop` in the engine's trash, both or
        neither. False when the entry is no longer the text `read`: another write changed it, or this very call did and
        its answer was lost."""
        return bool(await self._script(
            _REPLACE_ENTRY, [_key("checkpoints", model_id), MODELS, _key("trash", engine)],
            [name, read or "", new or "", model_id, engine, str(time.time()), *drop]))

    async def next_step(self, model_id: str) -> int:
        """One more than any number handed out for this model before."""
        return await self._script(_NEXT_STEP, [_key("counter", model_id), _key("steps", model_id)], [uuid.uuid4().hex])

    async def drop_counter(self, model_id: str) -> None:
        await self._command(b"DEL", _key("counter", model_id), _key("steps", model_id))

    async def adopt(self, stopped: str, engine: str) -> int:
        """`engine` writes the checkpoints of engine `stopped` from now on, and removes the directories it dropped.
        Returns how many models that is."""
        return await self._script(_ADOPT, [MODELS, _key("trash", stopped), _key("trash", engine)], [stopped, engine])

    # directories to remove -----------------------------------------------------

    async def trash(self, engine: str, older_than_s: float) -> List[str]:
        reply = await self._command(b"ZRANGEBYSCORE", _key("trash", engine), b"-inf",
                                                   str(time.time() - older_than_s).encode())
        return [path.decode() for path in reply]

    async def trash_removed(self, engine: str, path: str) -> None:
        await self._command(b"ZREM", _key("trash", engine), path.encode())

    # the records of a release that kept them as JSON files ---------------------

    async def taken_over(self, engine: str) -> Optional[float]:
        """When the engine's records were taken over; None when they were not."""
        at = await self._command(b"HGET", IMPORTED, engine.encode())
        return None if at is None else float(at)

    async def take_over(self, engine: str, runs: Dict[str, Doc], entries: Dict[str, Dict[str, str]],
                        counters: Dict[str, int]) -> bool:
        """Write an engine's earlier records and that they are here, all or nothing; False when they were already."""
        docs = {"runs": [[run_id, _score(run["created_at"]), _fields(run)] for run_id, run in runs.items()],
                "entries": [[m, name, text] for m, of_model in entries.items() for name, text in of_model.items()],
                "counters": [[m, str(step)] for m, step in counters.items()]}
        return bool(await self._script(_TAKE_OVER, [IMPORTED], [engine, str(time.time()), json.dumps(docs)]))
