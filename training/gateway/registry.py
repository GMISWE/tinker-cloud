"""The engines the gateway knows: who registered, where its socket is, when it last heartbeat.

The rows live in SQLite so every gateway worker sees a registration that landed on another
worker; each worker keeps a copy and re-reads the table on a short period (`refresh`), so a
request to an UP engine never reads it; a request that finds no engine, a DOWN one or an
unreachable one, refreshes on the spot. A row exists between register and unregister. It is UP until a fresh connect to its
socket is refused (`mark_down`); a DOWN row stays DOWN until the engine registers again, which writes a
new row with a new socket. A DOWN row also stays beside an UP row of another name that registered after it.
"""
import contextlib
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .dbfile import opened_alone
from .sockets import refuses

logger = logging.getLogger(__name__)


class RegistryUnavailable(Exception):
    """The shared file was busy or locked past the timeout (another worker holds it); the rows are as before."""


@contextlib.contextmanager
def _busy_is_unavailable():
    """A file another worker holds past the busy timeout raises RegistryUnavailable; the rows are as before."""
    try:
        yield
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise
        raise RegistryUnavailable(str(exc)) from exc


class RegistryConflict(Exception):
    """A registration the gateway cannot hold beside the current ones."""


@dataclass(frozen=True)
class EngineRow:
    name: str
    backend: str
    gpus: Optional[List[int]]   # None: the engine did not state them (no engines table yet)
    socket: str
    pid: int
    base_model_sampling: bool   # the engine serves bare base_model samplers (create_sampling_session)
    supported_models: List[dict]   # the engine's ModelInfo rows, as get_server_capabilities lists them
    registered_at: float
    last_heartbeat: float
    down_at: Optional[float]    # None: UP; else when a fresh connect to `socket` was refused

    @property
    def up(self) -> bool:
        return self.down_at is None

    @property
    def start(self) -> str:
        """Names one start of the engine: its socket's path is new for each, and stays when it registers again."""
        return self.socket

    def as_dict(self, now: float) -> dict:
        return {
            "name": self.name, "backend": self.backend, "gpus": self.gpus, "socket": self.socket,
            "pid": self.pid, "base_model_sampling": self.base_model_sampling, "state": "UP" if self.up else "DOWN",
            "heartbeat_age_s": round(now - self.last_heartbeat, 3),
        }


_COLUMNS = ("name, backend, gpus, socket, pid, base_model_sampling, supported_models, registered_at, last_heartbeat, "
            "down_at")


def _row(t: tuple) -> EngineRow:
    name, backend, gpus, socket, pid, base_model_sampling, supported_models, registered_at, last_heartbeat, down_at = t
    return EngineRow(name, backend, None if gpus is None else json.loads(gpus), socket, int(pid),
                     bool(base_model_sampling), json.loads(supported_models), float(registered_at),
                     float(last_heartbeat), None if down_at is None else float(down_at))


class Registry:
    """`path=None` keeps the rows in memory (one process)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path   # None: in memory, one process
        self._conn = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False,
                                     isolation_level=None, timeout=10.0)
        self._conn.execute("PRAGMA busy_timeout=10000")
        if path is not None:
            opened_alone(path, lambda: self._conn.execute("PRAGMA journal_mode=WAL"))
        self._conn.execute("""CREATE TABLE IF NOT EXISTS engines (
            name TEXT PRIMARY KEY, backend TEXT NOT NULL, gpus TEXT, socket TEXT NOT NULL, pid INTEGER NOT NULL,
            registered_at REAL NOT NULL, last_heartbeat REAL NOT NULL,
            base_model_sampling INTEGER NOT NULL)""")
        # a file written before engines declared base_model_sampling is migrated: an old row reads
        # 0, so the gateway refuses base-model sampling on that engine (400) until the engine
        # restarts and registers again
        columns = {r[1] for r in self._conn.execute("PRAGMA table_info(engines)").fetchall()}
        if "base_model_sampling" not in columns:
            self._conn.execute("ALTER TABLE engines ADD COLUMN base_model_sampling INTEGER NOT NULL DEFAULT 0")
        # an old row declares no models until its engine registers again; it was UP
        if "supported_models" not in columns:
            self._conn.execute("ALTER TABLE engines ADD COLUMN supported_models TEXT NOT NULL DEFAULT '[]'")
        if "down_at" not in columns:
            self._conn.execute("ALTER TABLE engines ADD COLUMN down_at REAL")
        self._rows: Dict[str, EngineRow] = {}
        self._on_drop: List[Callable[[EngineRow], None]] = []
        self._on_register: List[Callable[[EngineRow], None]] = []
        self.refresh()

    def close(self) -> None:
        self._conn.close()

    def on_drop(self, fn: Callable[[EngineRow], None]) -> None:
        """Called with a row that stops being current (unregistered or replaced by a new pid), in every worker."""
        self._on_drop.append(fn)

    def on_register(self, fn: Callable[[EngineRow], None]) -> None:
        """Called with each row this worker registers, after it is written."""
        self._on_register.append(fn)

    def register(self, name: str, backend: str, gpus: Optional[List[int]], socket: str, pid: int,
                 base_model_sampling: bool, supported_models: List[dict], alone: bool = False) -> EngineRow:
        """A new row for `name`, UP: it replaces the name's previous row, DOWN or not. `alone`: RegistryConflict
        when another name is registered UP, checked in the same transaction as the write, so two workers cannot
        each admit a different name; a DOWN row of another name is kept."""
        now = time.time()
        with _busy_is_unavailable():
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            if alone:
                other = self._conn.execute("SELECT name FROM engines WHERE name != ? AND down_at IS NULL "
                                           "ORDER BY name", (name,)).fetchone()
                if other is not None:
                    raise RegistryConflict(f"engine {other[0]!r} is registered; this gateway admits one engine, "
                                           f"not also {name!r}")
            old = self._conn.execute("SELECT pid FROM engines WHERE name = ?", (name,)).fetchone()
            self._conn.execute("INSERT OR REPLACE INTO engines (name, backend, gpus, socket, pid, base_model_sampling, supported_models, registered_at, last_heartbeat, down_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                               (name, backend, None if gpus is None else json.dumps(list(gpus)), socket, pid,
                                int(base_model_sampling), json.dumps(supported_models), now, now))
            self._conn.execute("COMMIT")
        except BaseException:   # the transaction's own rollback; the error goes on
            self._conn.execute("ROLLBACK")
            raise
        if old is not None:
            logger.warning("Engine %s registered again (pid %d replaces %d)", name, pid, old[0])
        logger.info("Engine %s registered: backend=%s socket=%s pid=%d gpus=%s", name, backend, socket, pid, gpus)
        self.refresh()
        for fn in self._on_register:
            fn(self._rows[name])
        return self._rows[name]

    def mark_down(self, row: EngineRow) -> None:
        """Mark `row`'s registration DOWN: a fresh connect to its socket was refused. A newer registration of
        the name (another socket) is left as it is."""
        with _busy_is_unavailable():
            marked = self._conn.execute("UPDATE engines SET down_at = ? WHERE name = ? AND socket = ? AND down_at IS NULL",
                                        (time.time(), row.name, row.socket)).rowcount
        if marked:   # not when already DOWN, nor for an earlier start's socket
            logger.warning("Engine %s marked DOWN: its socket %s refuses connections", row.name, row.socket)
        self.refresh()

    def mark_refusing_down(self) -> None:
        """Re-read the table and mark DOWN each UP row whose socket refuses a fresh connect."""
        self.refresh()
        for row in self.rows():
            if row.up and refuses(row.socket):
                self.mark_down(row)

    def heartbeat(self, name: str) -> bool:
        now = time.time()
        with _busy_is_unavailable():
            updated = self._conn.execute("UPDATE engines SET last_heartbeat = ? WHERE name = ?", (now, name)).rowcount
        if not updated:
            return False
        row = self._rows.get(name)
        if row is not None:
            self._rows[name] = EngineRow(row.name, row.backend, row.gpus, row.socket, row.pid, row.base_model_sampling,
                                         row.supported_models, row.registered_at, now, row.down_at)
        return True

    def unregister(self, name: str, socket: str) -> Optional[EngineRow]:
        """The row as the file held it, or None when `name` is not registered on `socket` (on any worker): a
        late unregister of an earlier start leaves the newer registration in place."""
        with _busy_is_unavailable():
            found = self._conn.execute(f"SELECT {_COLUMNS} FROM engines WHERE name = ? AND socket = ?",
                                       (name, socket)).fetchall()
            deleted = bool(found) and self._conn.execute("DELETE FROM engines WHERE name = ? AND socket = ?",
                                                         (name, socket)).rowcount
        if not deleted:
            return None
        logger.info("Engine %s unregistered", name)
        self.refresh()
        return _row(found[0])

    def refresh(self) -> None:
        """Re-read the table; a cached row that is gone or has a new pid is dropped (its callbacks run)."""
        with _busy_is_unavailable():
            found = self._conn.execute(f"SELECT {_COLUMNS} FROM engines").fetchall()
        fresh = {t[0]: _row(t) for t in found}
        for name, old in self._rows.items():
            new = fresh.get(name)
            if new is None or new.pid != old.pid or new.registered_at != old.registered_at:
                for fn in self._on_drop:
                    fn(old)
        self._rows = fresh

    def get(self, name: str) -> Optional[EngineRow]:
        return self._rows.get(name)

    def up_start(self, start: Optional[str]) -> Optional[EngineRow]:
        """The UP engine whose `EngineRow.start` this is, re-reading the table on a miss: it may have registered through another
        worker."""
        for refreshed in (False, True):
            if refreshed:
                self.refresh()
            for row in self._rows.values():
                if row.up and row.start == start:
                    return row
        return None

    def rows(self) -> List[EngineRow]:
        return list(self._rows.values())

    def first_up(self) -> Optional[EngineRow]:
        """The UP engine first by name: where a request goes that no engine owns; None while none is UP."""
        up = sorted((r for r in self._rows.values() if r.up), key=lambda r: r.name)
        return up[0] if up else None
