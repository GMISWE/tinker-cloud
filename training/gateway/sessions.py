"""Sessions, samplers and the model registry: one SQLite file under METADATA_DIR shared by every gateway worker.

The workers are processes, so the file is the source of truth and each worker caches only
samplers, which never change once written, and the stamps of the reap claims it took. A session
row is claimed for expiry inside one transaction, so N workers running the reaper free each model
once; a claim its worker did not settle is taken again once it is CLAIM_LEASE_S old. A model whose
create a running worker still waits on is not claimed until that create has its answer. A model an
engine holds that no row names is queued for deletion too, unless it is older than the store's recorded
birth (the first open of the file by a release that records it).
"""
import contextlib
import ctypes
import json
import logging
import os
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from ..utils.helpers import engine_name_of
from .dbfile import opened_alone

logger = logging.getLogger(__name__)

SESSION_COLUMNS = ("session_id, sdk_version, tags, user_metadata, created_at, last_heartbeat, finished_at, finish_reason, "
                   "finish_detail, display_name")
SAMPLER_COLUMNS = "sampler_id, session_id, model_id, base_model, model_path, pinned_version, client_counter"
# A model claimed for deletion is its worker's until the delete settles the claim (acknowledged, or
# released for a retry). A worker killed mid-free settles nothing, so a claim this old is taken again;
# so is one whose delete is still running, and the engine answers that second delete 409 (one delete
# per model at a time), which releases the claim for a later tick.
CLAIM_LEASE_S = 600.0
_CREATE_UNANSWERED = -1
CreateOutcome = Literal[True, False, None, "not_connected", "not_submitted"]


_process: Tuple[int, str] = (0, "")


def _worker() -> str:
    """This process as a holder of pending create requests: its pid and its start time, so a later
    process that is given the same pid is a different worker."""
    global _process
    if _process[0] != os.getpid():   # first call in this process
        stat = _stat(os.getpid())
        if stat is None:
            if sys.platform == "darwin":
                raise RuntimeError("proc_pidinfo returned nothing for this process; worker identity reads the host's process table")
            raise RuntimeError("/proc/self/stat is unreadable; worker identity reads the host's /proc")
        _process = (os.getpid(), stat[1])
    return f"{_process[0]}:{_process[1]}"


# proc_bsdinfo through pbi_start_tvusec. A returned size other than this is a layout change.
class _ProcBsdInfo(ctypes.Structure):
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),          # MAXCOMLEN
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


_libproc = None


def _darwin_lib():
    global _libproc
    if _libproc is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        _libproc = lib
    return _libproc


def _stat(pid: int) -> Optional[Tuple[str, str]]:
    """(state, start time) of `pid`, or None when no process this one can see holds it.
    Linux reads /proc. macOS reads proc_pidinfo. State is one letter, Z for a zombie."""
    if sys.platform == "darwin":
        return _stat_darwin(pid)
    try:
        with open(f"/proc/{pid}/stat") as f:
            stat = f.read()
    except (FileNotFoundError, PermissionError):   # gone, or another user's process that /proc hides
        return None
    fields = stat[stat.rindex(")") + 2:].split()   # after the parenthesised command name: field 3 on
    return fields[0], fields[19]                   # state (field 3), start time in clock ticks (field 22)


def _stat_darwin(pid: int) -> Optional[Tuple[str, str]]:
    info = _ProcBsdInfo()
    n = _darwin_lib().proc_pidinfo(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))  # PROC_PIDTBSDINFO
    if n == 0:   # ESRCH: gone, or a zombie this call does not return
        return None
    if n != ctypes.sizeof(info) or info.pbi_pid != pid:
        raise RuntimeError(f"proc_pidinfo({pid}) returned {n} bytes for pid {info.pbi_pid}")
    state = "Z" if info.pbi_status == 5 else "S"   # SZOMB
    return state, f"{info.pbi_start_tvsec}.{info.pbi_start_tvusec}"


def _worker_alive(worker: str) -> bool:
    """Whether the process that recorded `worker` still runs. Every worker of one gateway is a child of
    one supervisor, so all share one pid namespace and one /proc: the worker runs when its pid is held
    by a process with its start time that is not a zombie (a dead process its parent has not reaped
    yet still holds its pid). A pid reused by any other process has another start time."""
    pid, started = worker.split(":", 1)
    stat = _stat(int(pid))
    return stat is not None and stat[1] == started and stat[0] != "Z"


def _expired(session_id: str) -> str:
    """The reap reason of a model whose session expired or is gone."""
    return f"session {session_id} expired"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Sampler:
    sampler_id: str
    session_id: str
    model_id: Optional[str]        # None: a base-model sampler, or a pre-split row (base_model None too)
    base_model: Optional[str]
    model_path: Optional[str]
    pinned_version: Optional[int]  # the weight version the sampler was saved at; None: served live
    client_counter: int


@dataclass
class Session:
    session_id: str
    tags: List[str]
    user_metadata: Dict[str, Any]
    sdk_version: str
    created_at: str
    last_heartbeat: str
    finished_at: Optional[str]
    finish_reason: Optional[str]
    finish_detail: Optional[str]
    display_name: Optional[str]   # None: the client gave none
    model_ids: List[str]     # in model_seq_id order
    sampler_ids: List[str]

    def finished_message(self) -> str:
        """The 410 text of every request a finished session refuses."""
        return f"Session finished ({self.finish_reason}): {self.session_id}"


class SessionStore:
    """The gateway's durable state. `path=None` is an in-memory store for one process (tests)."""

    def __init__(self, path: Optional[Path]) -> None:
        self._conn = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False,
                                     isolation_level=None, timeout=10.0)
        self._conn.execute("PRAGMA busy_timeout=10000")
        self.reads = 0    # statements that read; tests/unit/gateway/test_hot_path.py pins the warm path at zero
        self.writes = 0
        self._claims: Dict[str, str] = {}   # model_id -> claimed_at of this store's claim; retry_reap releases only that
        if path is None:
            self._init()
        else:
            opened_alone(path, self._open_file)

    def _open_file(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init()

    def _init(self) -> None:
        c = self._conn
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY, sdk_version TEXT, tags TEXT, user_metadata TEXT,
            created_at TEXT NOT NULL, last_heartbeat TEXT NOT NULL,
            finished_at TEXT, finish_reason TEXT, finish_detail TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS samplers (
            sampler_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, model_id TEXT, base_model TEXT, model_path TEXT,
            created_at TEXT NOT NULL, client_counter INTEGER NOT NULL DEFAULT 0)""")
        c.execute("""CREATE TABLE IF NOT EXISTS session_models (
            session_id TEXT NOT NULL, model_id TEXT NOT NULL, model_seq_id INTEGER, base_model TEXT, model_path TEXT,
            created_at TEXT NOT NULL, PRIMARY KEY (session_id, model_id))""")
        # models queued for deletion, each with why: its session expired, or no row names it on its engine
        c.execute("""CREATE TABLE IF NOT EXISTS reaps (
            model_id TEXT PRIMARY KEY, reason TEXT NOT NULL, claimed_at TEXT)""")
        self._rebuild_model_reaps()
        # when the first open of this file by a release that records it happened: an engine model older than
        # that may belong to a store that was lost, and is not this store's to delete
        c.execute("CREATE TABLE IF NOT EXISTS store_birth (created_at TEXT NOT NULL)")
        c.execute("INSERT INTO store_birth (created_at) SELECT ? WHERE NOT EXISTS (SELECT 1 FROM store_birth)", (_now(),))
        # the engine of each model whose id names none (create-via-load), kept after the model is dropped: its
        # checkpoints, named tinker://<model_id>/..., stay on that engine
        c.execute("CREATE TABLE IF NOT EXISTS model_engines (model_id TEXT PRIMARY KEY, engine TEXT NOT NULL)")
        # a model's create requests that have no answer yet, per worker that forwarded them
        c.execute("""CREATE TABLE IF NOT EXISTS model_requests (
            model_id TEXT NOT NULL, worker TEXT NOT NULL, pending INTEGER NOT NULL, PRIMARY KEY (model_id, worker))""")
        # columns added after the first release; a pre-existing file lacks them
        self._add_missing_columns("sessions", {"finished_at": "TEXT", "finish_reason": "TEXT", "finish_detail": "TEXT",
                                               "display_name": "TEXT"})
        self._add_missing_columns("samplers", {"client_counter": "INTEGER NOT NULL DEFAULT 0", "pinned_version": "INTEGER"})
        # confirmed: 1 accepted (including legacy rows), 0 not accepted yet, -1 create with an
        # unknown transport outcome. Earlier releases may also have an unused `pending` column.
        self._add_missing_columns("session_models", {"engine": "TEXT", "confirmed": "INTEGER NOT NULL DEFAULT 1",
                                                     "create_hash": "TEXT"})
        # the engine a queued model lives on: a create-via-load id names none, and its row is gone once queued
        self._add_missing_columns("reaps", {"engine": "TEXT"})
        c.execute("CREATE INDEX IF NOT EXISTS idx_samplers_session ON samplers(session_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_sessions_heartbeat ON sessions(last_heartbeat)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_session_models_seq ON session_models(session_id, model_seq_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_session_models_model ON session_models(model_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_reaps_claimed ON reaps(claimed_at)")

    def _rebuild_model_reaps(self) -> None:
        """An earlier release queued reaps in `model_reaps(model_id, session_id NOT NULL, claimed_at)`. Its rows
        move to `reaps` with their session as the reason, and the old table goes: ALTER TABLE cannot drop
        a NOT NULL column, so this rebuilds where _add_missing_columns only adds."""
        if not self._read("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'model_reaps'"):
            return
        with self._transaction():
            for model_id, session_id, claimed_at in self._read("SELECT model_id, session_id, claimed_at FROM model_reaps"):
                self._write("INSERT OR IGNORE INTO reaps (model_id, reason, claimed_at) VALUES (?, ?, ?)",
                            (model_id, _expired(session_id), claimed_at))
            self._write("DROP TABLE model_reaps")

    def _add_missing_columns(self, table: str, columns: Dict[str, str]) -> None:
        present = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, decl in columns.items():
            if name not in present:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    def close(self) -> None:
        self._conn.close()

    @contextlib.contextmanager
    def _transaction(self):
        """One write transaction, taken at once (IMMEDIATE), so the other workers wait for it."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:   # the transaction's own rollback; the error goes on
            self._conn.execute("ROLLBACK")
            raise

    def _read(self, sql: str, params: Tuple = ()) -> List[Tuple]:
        self.reads += 1
        return self._conn.execute(sql, params).fetchall()

    def _write(self, sql: str, params: Tuple = ()) -> int:
        self.writes += 1
        return self._conn.execute(sql, params).rowcount

    # ---------------------------------------------------------------- sessions

    def create_session(self, tags: List[str], user_metadata: Dict[str, Any], sdk_version: str,
                       display_name: Optional[str]) -> str:
        session_id = str(uuid.uuid4())
        now = _now()
        self._write("INSERT INTO sessions (session_id, sdk_version, tags, user_metadata, created_at, last_heartbeat, display_name) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (session_id, sdk_version, json.dumps(tags), json.dumps(user_metadata), now, now, display_name))
        return session_id

    def exists(self, session_id: str) -> bool:
        return bool(self._read("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)))

    def get_session(self, session_id: str) -> Optional[Session]:
        rows = self._read(f"SELECT {SESSION_COLUMNS} FROM sessions WHERE session_id = ?", (session_id,))
        if not rows:
            return None
        return self._session(rows[0])

    def _session(self, r: Tuple) -> Session:
        models = self._read("SELECT model_id FROM session_models WHERE session_id = ? ORDER BY model_seq_id ASC", (r[0],))
        samplers = self._read("SELECT sampler_id FROM samplers WHERE session_id = ? ORDER BY created_at ASC", (r[0],))
        return Session(session_id=r[0], sdk_version=r[1], tags=json.loads(r[2]), user_metadata=json.loads(r[3]),
                       created_at=r[4], last_heartbeat=r[5],
                       finished_at=r[6], finish_reason=r[7], finish_detail=r[8], display_name=r[9],
                       model_ids=[m[0] for m in models], sampler_ids=[s[0] for s in samplers])

    def sessions_newest_first(self) -> List[Session]:
        """Every live session, newest first (ties: session_id descending): the search order."""
        return [self._session(r) for r in
                self._read(f"SELECT {SESSION_COLUMNS} FROM sessions ORDER BY created_at DESC, session_id DESC")]

    def list_sessions(self, limit: int, offset: int) -> List[str]:
        return [r[0] for r in self._read("SELECT session_id FROM sessions ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset))]

    def touch(self, session_id: str) -> Optional[bool]:
        """Record a heartbeat. True: recorded; False: the session has finished; None: unknown session."""
        if self._write("UPDATE sessions SET last_heartbeat = ? WHERE session_id = ? AND finished_at IS NULL", (_now(), session_id)):
            return True
        return False if self.exists(session_id) else None

    def finish(self, session_id: str, reason: str, detail: Optional[str]) -> Optional[Session]:
        """First-wins: a later finish leaves the recorded reason untouched. None: unknown session."""
        self._write("UPDATE sessions SET finished_at = ?, finish_reason = ?, finish_detail = ? WHERE session_id = ? AND finished_at IS NULL",
                    (_now(), reason, detail, session_id))
        return self.get_session(session_id)

    def claim_expired(self, timeout_s: float, lease_s: float = CLAIM_LEASE_S) -> List[Tuple[str, List[str]]]:
        """Drop sessions silent for longer than `timeout_s`, queue every model row whose session is gone
        (expired now, or deleted before a create's `add_model` wrote the row) and claim the queued models
        for deletion. A model a running worker still waits on a create for is left queued, whatever
        `lease_s`, with a warning each pass: until the create has its answer the engine may not have seen
        the id, and its 404 would not mean "gone". An active model claim stays hidden from the other
        workers until a failed delete releases it, or until it is `lease_s` old (its worker died or its
        delete is stuck): the model is claimed again."""
        now = datetime.now(timezone.utc)
        stamp = now.isoformat()
        cutoff = (now - timedelta(seconds=timeout_s)).isoformat()
        abandoned = (now - timedelta(seconds=lease_s)).isoformat()
        claimed: Dict[str, List[str]] = {}
        with self._transaction():
            for (session_id,) in self._read("SELECT session_id FROM sessions WHERE last_heartbeat < ?", (cutoff,)):
                self._write("DELETE FROM samplers WHERE session_id = ?", (session_id,))
                self._write("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            # every model row whose session is gone: expired now, or deleted before a create's add_model wrote it
            sessionless = "FROM session_models WHERE session_id NOT IN (SELECT session_id FROM sessions)"
            for model_id, session_id, engine in self._read(f"SELECT model_id, session_id, engine {sessionless}"):
                self._write("INSERT OR IGNORE INTO reaps (model_id, reason, engine) VALUES (?, ?, ?)",
                            (model_id, _expired(session_id), engine))
            self._write(f"DELETE {sessionless}")
            rows = self._read("SELECT reason, model_id, claimed_at FROM reaps "
                              "WHERE claimed_at IS NULL OR claimed_at < ? ORDER BY reason, model_id", (abandoned,))
            for reason, model_id, claimed_at in rows:
                holders = self._live_holders(model_id)
                if holders:   # its create is still on its way to the engine, whose 404 would not mean "gone"
                    logger.warning("Model %s is reaped, but its create from worker(s) %s has no answer yet; "
                                   "its reap waits", model_id, ", ".join(holders))
                    continue
                if claimed_at is not None:
                    logger.warning("Model %s was claimed for deletion at %s and never settled (its worker died "
                                   "or its delete is stuck); claiming it again", model_id, claimed_at)
                self._write("UPDATE reaps SET claimed_at = ? WHERE model_id = ?", (stamp, model_id))
                claimed.setdefault(reason, []).append(model_id)
        for model_ids in claimed.values():
            self._claims.update(dict.fromkeys(model_ids, stamp))
        return list(claimed.items())

    def retry_reap(self, model_id: str) -> None:
        """Make a failed model delete claimable again. Only this store's own claim is released: once
        the lease ran out another worker may have claimed the model, and that claim stands."""
        claimed_at = self._claims.pop(model_id, None)
        if claimed_at is not None:
            self._write("UPDATE reaps SET claimed_at = NULL WHERE model_id = ? AND claimed_at = ?",
                        (model_id, claimed_at))

    def queue_orphans(self, engine: str, created_at: Dict[str, str]) -> List[str]:
        """Queue for deletion, and return, each of `engine`'s models (id -> when the engine accepted its
        create, read from the engine before this call) that no model row nor reap names and that is newer
        than this store. A model's row is written before its create is forwarded, and an id is never
        reused, so a model the engine listed had its row before the list was read: one with no row now
        lost it, or was made around the gateway. A model whose delete ended after the list was read is
        queued again; its second delete gets 404 and drops the reap."""
        born = datetime.fromisoformat(self._read("SELECT created_at FROM store_birth")[0][0])
        known = {r[0] for r in self._read("SELECT model_id FROM session_models UNION SELECT model_id FROM reaps")}
        orphans = sorted(m for m, t in created_at.items() if m not in known and datetime.fromisoformat(t) > born)
        for model_id in orphans:
            self._write("INSERT OR IGNORE INTO reaps (model_id, reason, engine) VALUES (?, ?, ?)",
                        (model_id, f"no gateway row on engine {engine}", engine))
        return orphans

    # ------------------------------------------------------------------ models

    def models_at_sequence(self, session_id: str, model_seq_id: int) -> List[Tuple[str, Optional[str]]]:
        return self._read("SELECT model_id, create_hash FROM session_models WHERE session_id = ? AND model_seq_id = ?",
                          (session_id, model_seq_id))

    def add_model(self, session_id: str, model_id: str, model_seq_id: int, base_model: Optional[str],
                  engine: str, create_hash: Optional[str] = None) -> Optional[str]:
        """Reserve the sequence and count a pending request. Return None on conflict. When another
        worker reserved the same body on a different engine, return its ID without counting a request
        for the proposed ID. Resends leave the model row as it is.

        settle_model ends each request. A create the engine fails later is dropped when the
        engine reports it (a report that itself fails leaves the row to its delete or the reaper); a
        delete of a model the engine never had gets the engine's 404 and drops the row, unless a running
        worker waited on a create for it when the delete was sent or still does."""
        with self._transaction():
            rows = self.models_at_sequence(session_id, model_seq_id)
            if any(row != (model_id, create_hash) for row in rows):
                if create_hash is not None and len(rows) == 1 and rows[0][1] == create_hash:
                    return rows[0][0]
                return None
            self._write("INSERT INTO session_models (session_id, model_id, model_seq_id, base_model, created_at, engine, confirmed, create_hash) "
                        "VALUES (?, ?, ?, ?, ?, ?, 0, ?) ON CONFLICT (session_id, model_id) DO NOTHING",
                        (session_id, model_id, model_seq_id, base_model, _now(), engine, create_hash))
            if engine_name_of(model_id) is None:
                self._write("INSERT INTO model_engines (model_id, engine) VALUES (?, ?) "
                            "ON CONFLICT (model_id) DO NOTHING", (model_id, engine))
            self._write("INSERT INTO model_requests (model_id, worker, pending) VALUES (?, ?, 1) "
                        "ON CONFLICT (model_id, worker) DO UPDATE SET pending = pending + 1", (model_id, _worker()))
        return model_id

    def settle_model(self, model_id: str, outcome: CreateOutcome) -> None:
        """Settle one create that add_model counted. True confirms the model; None records no answer.
        A failed connect releases a reservation only if no attempt could have reached the engine.
        False releases an unconfirmed reservation with no live requests. A pre-submit refusal can
        also release an unanswered one: the engine checked that it holds neither the model nor its
        future before rejecting the same request."""
        worker = _worker()
        with self._transaction():
            self._write("UPDATE model_requests SET pending = pending - 1 WHERE model_id = ? AND worker = ?", (model_id, worker))
            self._write("DELETE FROM model_requests WHERE model_id = ? AND worker = ? AND pending <= 0", (model_id, worker))
            if outcome is True:
                self._write("UPDATE session_models SET confirmed = 1 WHERE model_id = ?", (model_id,))
            elif outcome == "not_connected":
                # A worker that died before settling may have sent the create too.
                self._write("DELETE FROM session_models WHERE model_id = ? AND confirmed = 0 AND create_hash IS NOT NULL "
                            "AND NOT EXISTS (SELECT 1 FROM model_requests WHERE model_id = ?)", (model_id, model_id))
            elif outcome is None:
                self._write("UPDATE session_models SET confirmed = ? WHERE model_id = ? "
                            "AND confirmed = 0 AND create_hash IS NOT NULL", (_CREATE_UNANSWERED, model_id))
            elif outcome is False or outcome == "not_submitted":
                if not self._live_holders(model_id):
                    unconfirmed = _CREATE_UNANSWERED if outcome == "not_submitted" else 0
                    self._write("DELETE FROM session_models WHERE model_id = ? AND confirmed IN (0, ?)",
                                (model_id, unconfirmed))
            else:
                raise ValueError(f"Unknown create outcome: {outcome!r}")

    def move_model(self, model_id: str, engine: str) -> None:
        """The model lives on `engine`, whatever engine was recorded for it before."""
        with self._transaction():
            self._write("UPDATE session_models SET engine = ? WHERE model_id = ?", (engine, model_id))
            self._write("UPDATE model_engines SET engine = ? WHERE model_id = ?", (engine, model_id))

    def create_pending(self, model_id: str) -> bool:
        """Whether a running worker still waits on a create request for `model_id`: until it has an
        answer the engine may not have seen the id. A read only, so a delete takes no write lock; a gone
        worker's rows count for nothing here, and are dropped where a refused create or a claim reads them."""
        workers = self._read("SELECT worker FROM model_requests WHERE model_id = ?", (model_id,))
        return any(_worker_alive(w) for (w,) in workers)

    def _live_holders(self, model_id: str) -> List[str]:
        """The running workers still waiting on a create request for `model_id`; a gone worker's
        requests are dropped here, since they hold nothing."""
        holders = [w for (w,) in self._read("SELECT worker FROM model_requests WHERE model_id = ?", (model_id,))]
        for gone in [w for w in holders if not _worker_alive(w)]:
            self._write("DELETE FROM model_requests WHERE model_id = ? AND worker = ?", (model_id, gone))
            holders.remove(gone)
        return holders

    def remove_model(self, model_id: str) -> Optional[str]:
        """Drop the model and pending reap rows; the session that owned it, or None."""
        rows = self._read("SELECT session_id FROM session_models WHERE model_id = ?", (model_id,))
        self._write("DELETE FROM reaps WHERE model_id = ?", (model_id,))
        self._write("DELETE FROM model_requests WHERE model_id = ?", (model_id,))
        self._claims.pop(model_id, None)
        if not rows:
            return None
        self._write("DELETE FROM session_models WHERE model_id = ?", (model_id,))
        return rows[0][0]

    def session_of_model(self, model_id: str) -> Optional[str]:
        rows = self._read("SELECT session_id FROM session_models WHERE model_id = ?", (model_id,))
        return rows[0][0] if rows else None

    def engine_of_model(self, model_id: str) -> Optional[str]:
        """The engine the model's row names, its reap's once queued, or the one recorded for its id after it
        was dropped; None without any, or for a row from before the column."""
        rows = self._read("SELECT engine FROM session_models WHERE model_id = ? UNION ALL "
                          "SELECT engine FROM reaps WHERE model_id = ? UNION ALL "
                          "SELECT engine FROM model_engines WHERE model_id = ?", (model_id, model_id, model_id))
        return rows[0][0] if rows else None

    def model_ids(self) -> List[str]:
        return [r[0] for r in self._read("SELECT model_id FROM session_models")]

    def unassigned_models(self) -> List[str]:
        """Model ids recorded or queued without an engine, whose id names none either: a create-via-load id
        an earlier release recorded before the store named engines."""
        rows = self._read("SELECT model_id FROM session_models WHERE engine IS NULL UNION "
                          "SELECT model_id FROM reaps WHERE engine IS NULL")
        return sorted(r[0] for r in rows if engine_name_of(r[0]) is None)

    def fill_engine(self, engine: str) -> int:
        """Record `engine` for every `unassigned_models` id: in a one-engine deployment they live on it."""
        ids = self.unassigned_models()
        for model_id in ids:
            self._write("UPDATE session_models SET engine = ? WHERE model_id = ? AND engine IS NULL", (engine, model_id))
            self._write("UPDATE reaps SET engine = ? WHERE model_id = ? AND engine IS NULL", (engine, model_id))
            self._write("INSERT INTO model_engines (model_id, engine) VALUES (?, ?) ON CONFLICT (model_id) DO NOTHING",
                        (model_id, engine))
        if ids:
            logger.info("Recorded engine %s for %d model(s) an earlier release left without one", engine, len(ids))
        return len(ids)

    # ---------------------------------------------------------------- samplers

    def add_sampler(self, sampler_id: str, session_id: str, model_id: Optional[str], base_model: Optional[str],
                    model_path: Optional[str], pinned_version: Optional[int]) -> Sampler:
        self._write("INSERT OR REPLACE INTO samplers (sampler_id, session_id, model_id, base_model, model_path, pinned_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (sampler_id, session_id, model_id, base_model, model_path, pinned_version, _now()))
        return Sampler(sampler_id, session_id, model_id, base_model, model_path, pinned_version, 0)

    def load_sampler(self, sampler_id: str) -> Optional[Sampler]:
        rows = self._read(f"SELECT {SAMPLER_COLUMNS} FROM samplers WHERE sampler_id = ?", (sampler_id,))
        return Sampler(*rows[0]) if rows else None

    def join(self, sampler_id: str) -> Optional[int]:
        """The next client id of a sampler (the creator is 0); None when the sampler is unknown."""
        with self._transaction():
            if not self._write("UPDATE samplers SET client_counter = client_counter + 1 WHERE sampler_id = ?", (sampler_id,)):
                return None
            counter = self._read("SELECT client_counter FROM samplers WHERE sampler_id = ?", (sampler_id,))[0][0]
        return int(counter)


class SamplerCache:
    """Per-worker cache of samplers: a hit costs no I/O, a miss reads the store once. Samplers never
    change, so an entry is right until its session is reaped, after which the engine answers 404
    for the model."""

    def __init__(self, store: SessionStore, max_entries: int = 65536) -> None:
        self._store = store
        self._max = max_entries
        self._cache: Dict[str, Sampler] = {}

    def lookup(self, sampler_id: str) -> Optional[Sampler]:
        sampler = self._cache.get(sampler_id)
        if sampler is None:   # the miss: one store read, cached when found (the warm path reads nothing)
            sampler = self._store.load_sampler(sampler_id)
            if sampler is not None:
                self.put(sampler)
        return sampler

    def put(self, sampler: Sampler) -> None:
        if len(self._cache) >= self._max:
            self._cache.clear()
        self._cache[sampler.sampler_id] = sampler
