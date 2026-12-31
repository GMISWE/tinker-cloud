"""Sessions, samplers and models in the state server, shared by every gateway worker. This module alone knows their keys.

    session:{<sid>}            hash, one JSON value per field of the session
    sessions                   sorted set of session ids by creation time
    heartbeats                 sorted set of session ids by their last heartbeat
    session_models:{<sid>}     hash, model_seq_id -> model id
    session_samplers:{<sid>}   sorted set of sampler ids by creation time
    sampler_sequences:{<sid>} hash, sampling_session_seq_id -> JSON [sampler id, create hash]
    sampler:{<sampler id>}     hash, one JSON value per field of the sampler
    joins:{<sampler id>}       hash, call id -> the client id it was given; gone a minute after the last call
    model:{<model id>}         hash: session, seq, base_model, engine, create_hash ('' for none), confirmed (1 accepted, 0 not
                               yet), last_request (the newest create request for it), sent (how many requests it had);
                               open:<request> (the number of a request not settled), refused (the highest number of a refused one),
                               lost (the highest number of one that got no answer, until a refusal shows that it made nothing),
                               tried ("1": a create-via-load for it found no engine). only_refused() says when the row goes
    creates                    hash, "<worker>|<uuid>" -> the model id of a create request that has no answer yet
    workers                    sorted set of gateway worker ids by when each last called; one not in it is gone
    reaps                      hash, model id -> JSON {reason, engine, claim, claimed_at} of a model queued for deletion
    store_birth                when this store began: an older engine model may belong to a store that was lost
    restarts                   list, "<from> <to>" of each restart of the state server: what it was given in that time may be lost
    reaper                     hash: last (the newest `listen`), hears_since (see `claim_expired`), run (the state server's run id)

A row of a model exists only under a session that exists: one script writes it, and one drops a session with all it has.
Every time is the state server's: the gateways may run on several machines, whose clocks differ.
"""
import json
import uuid
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from .connection import StateConnection
from .records import in_batches

# A model claimed for deletion is its worker's until the delete settles the claim (acknowledged, or released for a retry).
# A worker killed mid-free settles nothing, so a claim this old is taken again; so is one whose delete is still running, and
# the engine answers that second delete 409 (one delete per model at a time), which releases the claim for a later tick.
CLAIM_LEASE_S = 600.0
LISTEN_EVERY_S = 5.0   # how often each worker calls `listen`
_DEAF_S = 3 * LISTEN_EVERY_S         # no call of any worker for longer: until now no heartbeat could be recorded
_WORKER_LEASE_S = 6 * LISTEN_EVERY_S  # above _DEAF_S and one period: a shorter outage ends no worker's lease
CreateOutcome = Literal["accepted", "refused", "unanswered", "not_sent", "not_connected", "not_submitted"]

# a server whose memory is full still runs these: they overwrite or remove what is there, and so free it again
_WHEN_FULL = "#!lua flags=allow-oom\n"

_NOW = """
local time = redis.call('TIME')
local now_text = string.format('%d.%06d', time[1], time[2])
local now = tonumber(now_text)
"""

# listen(<worker>) before a script judges a silence; runs(<create request>): whether its worker still does
_LISTEN = _NOW + f"""
local function listen(worker)
  local last = tonumber(redis.call('HGET', 'reaper', 'last') or '')
  if not last or now - last > {_DEAF_S} then redis.call('HSET', 'reaper', 'hears_since', now_text) end
  local run, before = string.match(redis.call('INFO', 'server'), 'run_id:(%x+)'), redis.call('HGET', 'reaper', 'run')
  if before ~= run then
    if before and last then redis.call('RPUSH', 'restarts', string.format('%.6f %s', last, now_text)) end
    redis.call('HSET', 'reaper', 'run', run)
  end
  redis.call('HSET', 'reaper', 'last', now_text)
  redis.call('ZADD', 'workers', now_text, worker)
  local silent = now - {_WORKER_LEASE_S}
  if tonumber(redis.call('HGET', 'reaper', 'hears_since')) < silent then
    redis.call('ZREMRANGEBYSCORE', 'workers', '-inf', '(' .. string.format('%.6f', silent))
  end
end
local function runs(request) return redis.call('ZSCORE', 'workers', string.match(request, '^[^|]*')) end
"""

_CREATE_SESSION = _NOW + """
redis.call('HSET', KEYS[1], 'created_at', now_text, unpack(ARGV, 2))
redis.call('ZADD', 'sessions', now_text, ARGV[1])
redis.call('ZADD', 'heartbeats', now_text, ARGV[1])
"""

_GET_SESSION = """
local id = ARGV[1]
return {redis.call('HGETALL', 'session:{' .. id .. '}'), redis.call('HGETALL', 'session_models:{' .. id .. '}'),
        redis.call('ZRANGE', 'session_samplers:{' .. id .. '}', 0, -1)}
"""

# 1 recorded, 0 the session has finished, -1 there is none
_TOUCH = _WHEN_FULL + _NOW + """
if redis.call('EXISTS', KEYS[1]) == 0 then return -1 end
if redis.call('HEXISTS', KEYS[1], 'finished_at') == 1 then return 0 end
redis.call('ZADD', 'heartbeats', now_text, ARGV[1])
return 1
"""

_FINISH = _NOW + """
if redis.call('EXISTS', KEYS[1]) == 1 and redis.call('HEXISTS', KEYS[1], 'finished_at') == 0 then
  redis.call('HSET', KEYS[1], 'finished_at', now_text, unpack(ARGV))
end
"""

# the first call for a sampler stands: a repeated one changes neither its place in the session nor the engine it follows
_ADD_SAMPLER = _NOW + """
if redis.call('EXISTS', 'session:{' .. ARGV[1] .. '}') == 0 then return {'gone'} end
if ARGV[3] ~= '' then
  local held = redis.call('HGET', KEYS[2], ARGV[3])
  if held then
    held = cjson.decode(held)
    if held[2] ~= ARGV[4] then return {'conflict'} end
    return {'held', held[1]}
  end
end
if redis.call('EXISTS', KEYS[1]) == 1 then return {'held', ARGV[2]} end
redis.call('HSET', KEYS[1], unpack(ARGV, 5))
redis.call('ZADD', 'session_samplers:{' .. ARGV[1] .. '}', now_text, ARGV[2])
if ARGV[3] ~= '' then redis.call('HSET', KEYS[2], ARGV[3], cjson.encode({ARGV[2], ARGV[4]})) end
return {'held', ARGV[2]}
"""

_BIND_SAMPLER = _WHEN_FULL + """
local now = redis.call('HGET', KEYS[1], 'engine_start')
if now and now == ARGV[1] then
  redis.call('HSET', KEYS[1], 'engine_start', ARGV[2])
  return ARGV[2]
end
return now
"""

_JOIN = """
if redis.call('EXISTS', KEYS[1]) == 0 then return false end
local given = redis.call('HGET', KEYS[2], ARGV[1])
if given then return tonumber(given) end
given = redis.call('HINCRBY', KEYS[1], 'client_counter', 1)
redis.call('HSET', KEYS[2], ARGV[1], given)
redis.call('EXPIRE', KEYS[2], 60)
return given
"""

_MODEL_AT = """
local id = redis.call('HGET', KEYS[1], ARGV[1])
if not id then return false end
return {id, redis.call('HGET', 'model:{' .. id .. '}', 'create_hash')}
"""

# ARGV: session, model, seq, base_model, engine, create_hash, request, worker
_ADD_MODEL = _LISTEN + """
listen(ARGV[8])
if redis.call('EXISTS', 'session:{' .. ARGV[1] .. '}') == 0 then return {'gone'} end
local of_session = 'session_models:{' .. ARGV[1] .. '}'
local held = redis.call('HGET', of_session, ARGV[3])
if held then
  local hash = redis.call('HGET', 'model:{' .. held .. '}', 'create_hash')
  if hash ~= ARGV[6] or (held ~= ARGV[2] and hash == '') then return {'conflict'} end
  if held ~= ARGV[2] then return {'held', held} end
  redis.call('HSET', KEYS[1], 'last_request', ARGV[7])
else
  redis.call('HSET', of_session, ARGV[3], ARGV[2])
  redis.call('HSET', KEYS[1], 'session', ARGV[1], 'seq', ARGV[3], 'base_model', ARGV[4], 'engine', ARGV[5],
             'create_hash', ARGV[6], 'confirmed', '0', 'last_request', ARGV[7])
end
if redis.call('HSETNX', KEYS[1], 'open:' .. ARGV[7], '0') == 1 then
  redis.call('HSET', KEYS[1], 'open:' .. ARGV[7], redis.call('HINCRBY', KEYS[1], 'sent', 1))
end
redis.call('HSET', 'creates', ARGV[7], ARGV[2])
return {'held', ARGV[2]}
"""

_DROP_ROW = _WHEN_FULL + """
local function drop_row(id)
  local key = 'model:{' .. id .. '}'
  local row = redis.call('HMGET', key, 'session', 'seq')
  if not row[1] then return false end
  redis.call('HDEL', 'session_models:{' .. row[1] .. '}', row[2])
  redis.call('DEL', key)
  return row[1]
end
-- A refusal is taken to mean that no request up to its own number made the model. One with a higher number may have, and
-- so may one that ended without an answer (`lost`).
local function only_refused(key)
  local row = redis.call('HMGET', key, 'confirmed', 'refused', 'lost')
  if not row[2] or row[1] == '1' or row[3] then return false end
  local fields = redis.call('HGETALL', key)
  for i = 1, #fields, 2 do
    if string.sub(fields[i], 1, 5) == 'open:' and tonumber(fields[i + 1]) > tonumber(row[2]) then return false end
  end
  return true
end
"""

# forget_gone_creates() drops the creates of workers that are gone, and the rows only they still held; returns, for each
# model a running worker waits on, that create
_GONE_CREATES = _DROP_ROW + _LISTEN + """
local function forget_gone_creates()
  local waited_for = {}
  local creates = redis.call('HGETALL', 'creates')
  for i = 1, #creates, 2 do
    if runs(creates[i]) then waited_for[creates[i + 1]] = creates[i] end
  end
  for i = 1, #creates, 2 do
    local id = creates[i + 1]
    if not runs(creates[i]) then
      if not waited_for[id] and only_refused('model:{' .. id .. '}') then drop_row(id) end
      -- while the row stands, a refused connect must see that this worker may have sent the create
      if redis.call('EXISTS', 'model:{' .. id .. '}') == 0 then redis.call('HDEL', 'creates', creates[i]) end
    end
  end
  return waited_for
end
"""

# ARGV: model, request, outcome, worker
_SETTLE_MODEL = _DROP_ROW + _LISTEN + """
listen(ARGV[4])
if redis.call('HDEL', 'creates', ARGV[2]) == 0 then return end   -- settled before: this call was sent twice
local key = 'model:{' .. ARGV[1] .. '}'
local confirmed = redis.call('HGET', key, 'confirmed')
if not confirmed then return end
local hashed = redis.call('HGET', key, 'create_hash') ~= ''
local any, running = false, false
local creates = redis.call('HGETALL', 'creates')
for i = 1, #creates, 2 do
  if creates[i + 1] == ARGV[1] then
    any = true
    if runs(creates[i]) then running = true end
  end
end
local number = tonumber(redis.call('HGET', key, 'open:' .. ARGV[2]) or 0)   -- 0: sent for a row that was dropped since
redis.call('HDEL', key, 'open:' .. ARGV[2])
local function raise_to_number(field)
  if number >= tonumber(redis.call('HGET', key, field) or 0) then redis.call('HSET', key, field, number) end
end
local outcome = ARGV[3]
if outcome == 'accepted' then redis.call('HSET', key, 'confirmed', '1')
elseif outcome == 'unanswered' then
  raise_to_number('lost')
  redis.call('HDEL', key, 'refused')   -- the engine may have acted on this one after it refused the other
elseif outcome == 'refused' or outcome == 'not_submitted' then
  raise_to_number('refused')
  local lost = tonumber(redis.call('HGET', key, 'lost') or 0)
  if (outcome == 'not_submitted' or not hashed) and number >= lost then redis.call('HDEL', key, 'lost') end
elseif outcome == 'not_connected' and not hashed then redis.call('HSET', key, 'tried', '1')
elseif outcome == 'not_sent' or outcome == 'not_connected' then
  -- `any`: a worker that is gone may have sent the create too
  local may_be_made = redis.call('HEXISTS', key, 'tried') == 1 or redis.call('HEXISTS', key, 'lost') == 1
  if confirmed == '0' and not any and not may_be_made then drop_row(ARGV[1]) end
else return redis.error_reply('unknown create outcome') end
if not running and only_refused(key) then drop_row(ARGV[1]) end
"""

# ARGV: model, worker
_CREATE_PENDING = _WHEN_FULL + _LISTEN + """
listen(ARGV[2])
local creates = redis.call('HGETALL', 'creates')
for i = 1, #creates, 2 do
  if creates[i + 1] == ARGV[1] and runs(creates[i]) then return 1 end
end
return 0
"""

# ARGV: model, the last_request read before its delete was sent ('' for no row), '1' when the engine had the model
_REMOVE_MODEL = _DROP_ROW + """
local request = redis.call('HGET', 'model:{' .. ARGV[1] .. '}', 'last_request')
local again = request and request ~= ARGV[2]
if ARGV[3] == '1' or not again then redis.call('HDEL', 'reaps', ARGV[1]) end
if not again then drop_row(ARGV[1]) end
return again and 0 or 1
"""

_REMOVE_FAILED = _DROP_ROW + """
if redis.call('HGET', 'model:{' .. ARGV[1] .. '}', 'engine') ~= ARGV[2] then return 0 end
drop_row(ARGV[1])
return 1
"""

_ENGINE_OF = """
local engine = redis.call('HGET', 'model:{' .. ARGV[1] .. '}', 'engine')
if engine then return engine end
local reap = redis.call('HGET', 'reaps', ARGV[1])
return reap and cjson.decode(reap).engine
"""

_MOVE_MODEL = _WHEN_FULL + """
if redis.call('EXISTS', KEYS[1]) == 1 then redis.call('HSET', KEYS[1], 'engine', ARGV[1]) end
"""

# ARGV: worker, timeout, lease, claim id
_CLAIM_EXPIRED = _GONE_CREATES + """
local claim = ARGV[4]
listen(ARGV[1])
local cutoff = now - tonumber(ARGV[2])
if tonumber(redis.call('HGET', 'reaper', 'hears_since')) < cutoff then
  for _, sid in ipairs(redis.call('ZRANGEBYSCORE', 'heartbeats', '-inf', '(' .. string.format('%.6f', cutoff))) do
    for _, id in ipairs(redis.call('HVALS', 'session_models:{' .. sid .. '}')) do
      local engine = redis.call('HGET', 'model:{' .. id .. '}', 'engine')
      redis.call('HSETNX', 'reaps', id, cjson.encode({reason = 'session ' .. sid .. ' expired', engine = engine}))
      redis.call('DEL', 'model:{' .. id .. '}')
    end
    for _, id in ipairs(redis.call('ZRANGE', 'session_samplers:{' .. sid .. '}', 0, -1)) do
      redis.call('DEL', 'sampler:{' .. id .. '}', 'joins:{' .. id .. '}')
    end
    redis.call('DEL', 'session:{' .. sid .. '}', 'session_models:{' .. sid .. '}', 'session_samplers:{' .. sid .. '}',
               'sampler_sequences:{' .. sid .. '}')
    redis.call('ZREM', 'sessions', sid)
    redis.call('ZREM', 'heartbeats', sid)
  end
end
local waited_for = forget_gone_creates()
local claimed = {}
local reaps = redis.call('HGETALL', 'reaps')
for i = 1, #reaps, 2 do
  local id, reap = reaps[i], cjson.decode(reaps[i + 1])
  if waited_for[id] then claimed[#claimed + 1] = {'waits', id, waited_for[id]}
  elseif reap.claim == claim then claimed[#claimed + 1] = {'claimed', id, reap.reason, ''}   -- this call, sent again
  elseif not reap.claim or tonumber(reap.claimed_at) < now - tonumber(ARGV[3]) then
    claimed[#claimed + 1] = {'claimed', id, reap.reason, reap.claimed_at or ''}
    reap.claim, reap.claimed_at = claim, now_text
    redis.call('HSET', 'reaps', id, cjson.encode(reap))
  end
end
return claimed
"""

_RELEASE_CLAIM = _WHEN_FULL + """
local text = redis.call('HGET', 'reaps', ARGV[1])
if not text then return end
local reap = cjson.decode(text)
if reap.claim ~= ARGV[2] then return end
reap.claim, reap.claimed_at = nil, nil
redis.call('HSET', 'reaps', ARGV[1], cjson.encode(reap))
"""

_BEGIN = _NOW + "redis.call('SETNX', 'store_birth', now_text)"

# ARGV: engine, worker, then a model id and how many seconds ago the engine took its create, for each model the engine holds
_QUEUE_ORPHANS = _WHEN_FULL + _LISTEN + """
listen(ARGV[2])
redis.call('SETNX', 'store_birth', now_text)
local restarts = redis.call('LRANGE', 'restarts', 0, -1)
local function may_be_lost(at)   -- its row was written, and a crash of the state server took it
  for _, restart in ipairs(restarts) do
    local from, to = string.match(restart, '(%S+) (%S+)')
    if at >= tonumber(from) and at <= tonumber(to) then return true end
  end
  return false
end
local born, orphans = tonumber(redis.call('GET', 'store_birth')), {}
for i = 3, #ARGV, 2 do
  local id, at = ARGV[i], now - tonumber(ARGV[i + 1])
  if at > born and not may_be_lost(at) and redis.call('EXISTS', 'model:{' .. id .. '}') == 0
     and redis.call('HEXISTS', 'reaps', id) == 0 then
    redis.call('HSET', 'reaps', id, cjson.encode({reason = 'no gateway row on engine ' .. ARGV[1], engine = ARGV[1]}))
    orphans[#orphans + 1] = id
  end
end
return orphans
"""


class SessionGone(LookupError):
    """The session expired between the check that found it and the write under it."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"Session not found: {session_id}")


@dataclass(frozen=True)
class Sampler:
    sampler_id: str
    session_id: str
    model_id: Optional[str]        # None: a base-model sampler
    base_model: str
    model_path: Optional[str]
    pinned_version: Optional[int]  # the weight version the sampler was saved at; None: served live
    engine_start: Optional[str] = None   # EngineRow.start of the engine that serves it; None: a base model


@dataclass(frozen=True)
class Session:
    session_id: str
    tags: List[str]
    user_metadata: Dict[str, Any]
    sdk_version: str
    created_at: str
    display_name: Optional[str]   # None: the client gave none
    model_ids: List[str]          # in model_seq_id order
    sampler_ids: List[str]
    finished_at: Optional[str] = None
    finish_reason: Optional[str] = None
    finish_detail: Optional[str] = None

    def finished_message(self) -> str:
        """The 410 text of every request a finished session refuses."""
        return f"Session finished ({self.finish_reason}): {self.session_id}"


@dataclass(frozen=True)
class Claims:
    """What one reaper pass took: models by the reason they go, and those whose create has no answer yet, with the worker
    that waits for it. `stale`: the claimed ones an earlier claim never settled."""
    claim: str
    models: List[Tuple[str, List[str]]]
    waiting: Dict[str, str]
    stale: List[str]


def _key(kind: str, owner: str) -> bytes:
    return f"{kind}:{{{owner}}}".encode()


def _pairs(reply: Sequence[bytes]) -> Dict[str, bytes]:
    return {reply[i].decode(): reply[i + 1] for i in range(0, len(reply), 2)}


def _fields(doc: Dict[str, Any]) -> List[str]:
    return [text for name, value in doc.items() for text in (name, json.dumps(value))]


class SessionStore:
    """Raises the client's StateUnavailable and StateRefused. Each call may be sent twice, and leaves the same state."""

    def __init__(self, state_url: Optional[str]) -> None:
        self._state = StateConnection(state_url)
        self._worker = uuid.uuid4().hex   # a store is one gateway worker's, and a restarted worker is another

    async def begin(self) -> None:
        """Record when this store began, unless it is recorded. A store that lost its data begins again at the next
        `queue_orphans`."""
        await self._state.script(_BEGIN, [], [])

    # sessions ------------------------------------------------------------------

    async def create_session(self, tags: List[str], user_metadata: Dict[str, Any], sdk_version: str,
                             display_name: Optional[str]) -> str:
        session_id = str(uuid.uuid4())
        await self._state.script(_CREATE_SESSION, [_key("session", session_id)], [session_id, *_fields({
            "tags": tags, "user_metadata": user_metadata, "sdk_version": sdk_version, "display_name": display_name})])
        return session_id

    async def get_session(self, session_id: str) -> Optional[Session]:
        session, models, samplers = await self._state.script(_GET_SESSION, [], [session_id])
        if not session:
            return None
        by_seq = sorted((int(seq), model_id.decode()) for seq, model_id in _pairs(models).items())
        doc = {name: json.loads(value) for name, value in _pairs(session).items()}
        times = {name: datetime.fromtimestamp(doc.pop(name), tz=timezone.utc).isoformat()
                 for name in ("created_at", "finished_at") if name in doc}   # no finished_at: the session is open
        return Session(session_id=session_id, model_ids=[m for _, m in by_seq], sampler_ids=[s.decode() for s in samplers],
                       **times, **doc)

    async def sessions_newest_first(self) -> List[Session]:
        """Every live session, newest first (ties: session_id descending): the search order."""
        ids = [i.decode() for i in await self._state.command(b"ZREVRANGE", b"sessions", b"0", b"-1")]
        return [s for s in (await in_batches(ids, self.get_session)).values() if s is not None]   # None: expired meanwhile

    async def list_sessions(self, limit: int, offset: int) -> List[str]:
        return [i.decode() for i in await self._state.command(b"ZREVRANGE", b"sessions", str(offset).encode(),
                                                              str(min(offset + limit - 1, 2**63 - 1)).encode())]

    async def touch(self, session_id: str) -> Optional[bool]:
        """Record a heartbeat. True: recorded; False: the session has finished; None: unknown session."""
        found = await self._state.script(_TOUCH, [_key("session", session_id)], [session_id])
        return {1: True, 0: False, -1: None}[found]

    async def finish(self, session_id: str, reason: str, detail: Optional[str]) -> Optional[Session]:
        """First-wins: a later finish leaves the recorded reason untouched. None: unknown session."""
        await self._state.script(_FINISH, [_key("session", session_id)], _fields({
            "finish_reason": reason, "finish_detail": detail}))
        return await self.get_session(session_id)

    # deletions -----------------------------------------------------------------

    async def claim_expired(self, timeout_s: float, lease_s: float = CLAIM_LEASE_S) -> Claims:
        """Drop the sessions silent for longer than `timeout_s`, queue their models, and claim the queued ones for deletion.

        A session is silent only while it could be heard: once the state server or every gateway was away (`listen`), no
        session expires before `timeout_s` more. A model a running worker still waits on a create for is not
        claimed: until the create has its answer the engine may not have seen the id, and its 404 would not mean "gone"."""
        claim = uuid.uuid4().hex
        reply = await self._state.script(_CLAIM_EXPIRED, [], [
            self._worker, str(timeout_s), str(lease_s), claim])
        by_reason: Dict[str, List[str]] = {}
        waiting, stale = {}, []
        for what, model_id, about, *claimed_before in sorted([x.decode() for x in row] for row in reply):
            if what == "waits":
                waiting[model_id] = about.split("|", 1)[0]
                continue
            by_reason.setdefault(about, []).append(model_id)
            if claimed_before != [""]:
                stale.append(model_id)
        return Claims(claim, sorted(by_reason.items()), waiting, stale)

    async def listen(self) -> None:
        """Say that this worker runs and that heartbeats can be recorded now; each worker does every LISTEN_EVERY_S. One that
        did not for _WORKER_LEASE_S counts as gone until its next call: its creates then hold up no deletion, and no
        model_seq_id of a create the engine refused."""
        await self._state.script(_GONE_CREATES + "listen(ARGV[1])\nforget_gone_creates()", [], [self._worker])

    async def release_claim(self, model_id: str, claim: str) -> None:
        """Make a model whose delete failed claimable again; a later claim of another worker stands."""
        await self._state.script(_RELEASE_CLAIM, [], [model_id, claim])

    async def queue_orphans(self, engine: str, ages_s: Dict[str, float]) -> List[str]:
        """Queue for deletion, and return, each of `engine`'s models (id -> how long ago the engine accepted its create, by
        the engine's clock, read from it before this call) that no model row nor reap names and that is newer than this
        store. A model's row is written before its create is forwarded, so a model the engine listed had its row before the
        list was read: one with no row now lost it, or was made around the gateway. One whose row a crash of the state
        server may have taken is left alone: its client may still use it. It goes with its engine."""
        listed = [text for m, age in sorted(ages_s.items()) for text in (m, f"{age:.6f}")]
        return [m.decode() for m in await self._state.script(_QUEUE_ORPHANS, [], [engine, self._worker, *listed])]

    # models --------------------------------------------------------------------

    async def model_at_sequence(self, session_id: str, model_seq_id: int) -> Optional[Tuple[str, Optional[str]]]:
        """The model reserved there and its create's hash (None for a create-via-load)."""
        found = await self._state.script(_MODEL_AT, [_key("session_models", session_id)], [str(model_seq_id)])
        return None if found is None else (found[0].decode(), found[1].decode() or None)

    def new_create_request(self) -> str:
        """An id for one create request this worker forwards. It names the worker, so a request whose worker is gone holds
        nothing."""
        return f"{self._worker}|{uuid.uuid4().hex}"

    async def add_model(self, session_id: str, model_id: str, model_seq_id: int, base_model: Optional[str], engine: str,
                        create_hash: Optional[str], request: str) -> Optional[str]:
        """Reserve the sequence for `model_id` and record that `request`, a create for it, has no answer yet; `settle_model`
        ends the request. Returns the id reserved there: another one when another worker reserved the same body on a
        different engine, and None when another body holds the sequence; neither records the request. A resend leaves the
        row as it is. SessionGone when the session is no longer there."""
        what, *held = await self._state.script(_ADD_MODEL, [_key("model", model_id)], [
            session_id, model_id, str(model_seq_id), base_model or "", engine, create_hash or "", request, self._worker])
        if what == b"gone":
            raise SessionGone(session_id)
        return held[0].decode() if held else None

    async def settle_model(self, model_id: str, request: str, outcome: CreateOutcome) -> None:
        """End one create request. Once none runs, the row stays if the engine may hold the model:

        - one was `accepted`, which confirms the model; or
        - one was `unanswered`, and none sent after it was `not_submitted` since: with that the engine says that it has
          neither the model nor its future. For a create-via-load `refused` counts as `not_submitted`; or
        - its worker is gone, and none sent after it was `refused` or `not_submitted`; or
        - the model is a create-via-load's, one was `not_connected`, and none was `refused` or `not_submitted`.

        `not_sent`: the request was never forwarded."""
        await self._state.script(_SETTLE_MODEL, [], [model_id, request, outcome, self._worker])

    async def create_pending(self, model_id: str) -> bool:
        """Whether a running worker still waits on a create for `model_id`: the engine may not have seen the id yet."""
        return bool(await self._state.script(_CREATE_PENDING, [], [model_id, self._worker]))

    async def last_request(self, model_id: str) -> str:
        """The newest create request for the model, '' when it has no row; `remove_model` takes it."""
        found = await self._state.command(b"HGET", _key("model", model_id), b"last_request")
        return "" if found is None else found.decode()

    async def remove_model(self, model_id: str, last_request: str, deleted: bool) -> bool:
        """The model is not on its engine: the engine `deleted` it, or knew none. Drop its reap and its row. False when a
        create was forwarded for it since `last_request` was read: the row stays, and the reap too unless `deleted`, for the
        engine may have the model since."""
        return bool(await self._state.script(_REMOVE_MODEL, [], [model_id, last_request, "1" if deleted else "0"]))

    async def remove_failed(self, model_id: str, engine: str) -> bool:
        """Drop the row of a create that failed on `engine`; False when no row names the model there."""
        return bool(await self._state.script(_REMOVE_FAILED, [], [model_id, engine]))

    async def move_model(self, model_id: str, engine: str) -> None:
        """The model lives on `engine`, whatever engine was recorded for it before."""
        await self._state.script(_MOVE_MODEL, [_key("model", model_id)], [engine])

    async def session_of_model(self, model_id: str) -> Optional[str]:
        found = await self._state.command(b"HGET", _key("model", model_id), b"session")
        return None if found is None else found.decode()

    async def engine_of_model(self, model_id: str) -> Optional[str]:
        """The engine the model's row names, or its reap once queued; None without either."""
        found = await self._state.script(_ENGINE_OF, [], [model_id])
        return None if found is None else found.decode()

    # samplers ------------------------------------------------------------------

    async def sampler_at_sequence(self, session_id: str, sampling_session_seq_id: int) -> Optional[Tuple[str, str]]:
        """The sampler reserved there and its create's hash; None when no create holds the sequence."""
        found = await self._state.command(b"HGET", _key("sampler_sequences", session_id), str(sampling_session_seq_id).encode())
        if found is None:
            return None
        sampler_id, create_hash = json.loads(found)
        return sampler_id, create_hash

    async def add_sampler(self, sampler: Sampler, *, sequence: Optional[Tuple[int, str]] = None) -> Optional[str]:
        """Return the sampler id reserved for this create's (sequence, payload hash), or None for a conflicting body.
        Saves carry no sequence: the first record of their sampler id stands. SessionGone when its session is gone."""
        what, *held = await self._state.script(_ADD_SAMPLER, [
            _key("sampler", sampler.sampler_id), _key("sampler_sequences", sampler.session_id)], [
                sampler.session_id, sampler.sampler_id, *([str(sequence[0]), sequence[1]] if sequence is not None else ["", ""]),
                *_fields({f.name: getattr(sampler, f.name) for f in fields(sampler)})])
        if what == b"gone":
            raise SessionGone(sampler.session_id)
        return held[0].decode() if held else None

    async def load_sampler(self, sampler_id: str) -> Optional[Sampler]:
        row = _pairs(await self._state.command(b"HGETALL", _key("sampler", sampler_id)))
        row.pop("client_counter", None)   # absent until a client joins
        return Sampler(**{name: json.loads(value) for name, value in row.items()}) if row else None

    async def bind_sampler(self, sampler: Sampler, engine_start: str) -> Optional[Sampler]:
        """`sampler` on another engine start, the one its record names now: `engine_start`, or what another worker wrote
        since `sampler` was read. None when the sampler is gone."""
        bound = await self._state.script(_BIND_SAMPLER, [_key("sampler", sampler.sampler_id)],
                                         [json.dumps(sampler.engine_start), json.dumps(engine_start)])
        return None if bound is None else replace(sampler, engine_start=json.loads(bound))

    async def join(self, sampler_id: str) -> Optional[int]:
        """The next client id of a sampler (the creator is 0); None when the sampler is unknown."""
        return await self._state.script(_JOIN, [_key("sampler", sampler_id), _key("joins", sampler_id)], [uuid.uuid4().hex])
