"""An engine's own directory, `<METADATA_DIR>/engines/<name>/`, held under an exclusive lock while the engine runs.

An engine start purges its futures store and sweeps its records (`api.py` startup), which assumes one owner:
two engines sharing one directory failed with `database is locked`. The lock makes a second start of a name
exit before it registers. A release before this one kept the same files at `METADATA_DIR` itself; a one-engine
deployment's engine moves them into its directory, and with two or more engines nobody can tell whose they are.
"""
import contextlib
import errno
import fcntl
import os
from pathlib import Path
from typing import Iterator

from ..config import StorageConfig

_LOCK_FILE = ".lock"
# at METADATA_DIR: held while an engine moves an earlier release's files, so two names never split them
_MOVE_LOCK_FILE = ".engines.lock"


class EngineDirRefused(RuntimeError):
    """The engine may not use its directory; the message names the directory or the files in the way."""


def _locked(path: Path, name: str) -> int:
    """The descriptor that holds the lock of engine `name`'s directory; EngineDirRefused while another process does."""
    fd = os.open(path / _LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        # a record lock, not flock: a child the engine forks does not inherit it (fcntl(2)), so the lock
        # ends with this process even while an orphaned child lives
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        raise EngineDirRefused(f"{path} is held by another start of engine {name!r}") from None
    return fd


@contextlib.contextmanager
def held_for_a_stopped_engine(storage: StorageConfig, name: str) -> Iterator[None]:
    """Hold the directory of an engine that does not run. Never for this process's own engine: closing any descriptor
    of the file ends the process's record lock on it (fcntl(2))."""
    fd = _locked(storage.engine_dir(name), name)
    try:
        yield
    finally:
        os.close(fd)


class EngineDir:
    """Engine `name`'s directory, locked until `close()` or the process exits."""

    def __init__(self, storage: StorageConfig, name: str, one_engine: bool) -> None:
        """Lock the directory, then, in a one-engine deployment (`one_engine`), move an earlier release's files
        into it. EngineDirRefused when another process holds the lock, when those files exist beside two or
        more engines, or when a file of the same name is already in the directory."""
        self.path = storage.engine_dir(name)
        self.path.mkdir(parents=True, exist_ok=True)
        self._fd = _locked(self.path, name)
        try:
            move_lock = os.open(storage.metadata_dir / _MOVE_LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.lockf(move_lock, fcntl.LOCK_EX)
                self._move_legacy(storage, one_engine)   # lists the files under the lock
            finally:
                os.close(move_lock)
        except BaseException:
            os.close(self._fd)
            raise

    def _move_legacy(self, storage: StorageConfig, one_engine: bool) -> None:
        legacy = storage.legacy_engine_files()
        if not legacy:
            return
        if not one_engine:
            raise EngineDirRefused(f"files of an earlier release at {storage.metadata_dir} belong to no one engine "
                                   f"of several: {', '.join(str(p) for p in legacy)}")
        taken = [self.path / p.name for p in legacy if (self.path / p.name).exists()]
        if taken:
            raise EngineDirRefused(f"cannot move {', '.join(str(p) for p in legacy)} into {self.path}: "
                                   f"{', '.join(str(p) for p in taken)} already there")
        for p in legacy:
            os.rename(p, self.path / p.name)

    def close(self) -> None:
        os.close(self._fd)
