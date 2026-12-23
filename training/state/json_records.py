"""Taking over the records a release before the state server kept as JSON files under `<METADATA_DIR>/engines/<name>/`.

The files are read and never changed. An engine's records and the mark that they are here are one write, so a crash
leaves either all of them or none, and the next start reads the files again. An engine does it for its own directory
and for those of engines that start no more, and holds the directory's lock while it does: an engine of the earlier
release that still runs goes on writing files. The gateway only asks what is `waiting`.
"""
import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..checkpoints.store import REPLACED_DIRNAME, entry_text, size_of
from ..config import EnginesTable, StorageConfig, is_engine_name
from ..storage.engine_dir import EngineDirRefused, held_for_a_stopped_engine
from .records import Records


logger = logging.getLogger(__name__)


class RecordsUnreadable(RuntimeError):
    """Files that hold no record; the message names each. Taking over the others would lose these without a word."""


def _each(paths: Iterable[Path], bad: List[str], take: Callable[[Path, Dict[str, Any]], None]) -> None:
    """`take` each file's record; a file that holds none, or one that lacks what a record has, goes to `bad`."""
    for path in sorted(paths):
        try:
            take(path, json.loads(path.read_text()))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
            bad.append(f"{path} ({type(exc).__name__}: {exc})")


def _entry(base: Path, model_id: str, rec: Dict[str, Any]) -> str:
    """The entry of a checkpoint record. Its files stay where they are. A save the old server left unfinished comes over
    as unfinished, over the checkpoint it was replacing; that one's files may have been moved aside for it."""
    own = f"{rec['kind']}/{rec['name']}"
    rec = {"error": None, **rec}   # absent on the oldest records
    replaced, kept = rec.pop("replaces", None), rec.pop("replaced_root", None)
    if rec["ephemeral"]:   # no files
        return entry_text(None, {**rec, "dir": None}) if rec["status"] == "pending" else entry_text({**rec, "dir": None}, None)
    if rec["status"] != "pending":
        return entry_text({**rec, "dir": own, "size_bytes": size_of(base / model_id / own)}, None)
    if replaced is None or kept is None:   # kept None: the replaced one had no files, so those there are the save's
        return entry_text(None, {**rec, "dir": own, "size_bytes": None})
    aside = f"{REPLACED_DIRNAME}/{kept}"
    moved = (base / model_id / aside).is_dir()
    old = aside if moved else own
    return entry_text({**replaced, "dir": old, "size_bytes": size_of(base / model_id / old)},
                      {**rec, "dir": own if moved else None, "size_bytes": None})


def _load(directory: Path, base: Path) -> Tuple[Dict, Dict, Dict]:
    bad: List[str] = []
    runs: Dict[str, Dict[str, Any]] = {}
    entries: Dict[str, Dict[str, str]] = {}
    counters: Dict[str, int] = {}

    def run(path: Path, doc: Dict[str, Any]) -> None:
        datetime.fromisoformat(doc["created_at"])
        runs[path.stem] = doc

    def checkpoint(path: Path, doc: Dict[str, Any]) -> None:
        model_id = path.parent.name
        if path.stem != "counter":
            if "kind" not in doc or "name" not in doc:   # an older layout's, never listed
                return
            entries.setdefault(model_id, {})[path.stem] = _entry(base, model_id, doc)
            if doc["step"] is None:   # an ephemeral save
                return
        # a model saved before the counter had a file counts from its saves
        counters[model_id] = max(counters.get(model_id, 0), int(doc["step"]))
    _each((directory / "training_runs").glob("*.json"), bad, run)
    _each((directory / "checkpoints").glob("*/*.json"), bad, checkpoint)
    if bad:
        raise RecordsUnreadable("records of an earlier release cannot be read; repair or move away: " + ", ".join(bad))
    return runs, entries, counters


def _has_records(directory: Path) -> bool:
    return any((directory / name).is_dir() for name in ("training_runs", "checkpoints"))


def _engines_with_records(storage: StorageConfig) -> List[str]:
    """What no engine can be named, such as an operator's copy `<name>.bak`, holds no engine's records."""
    return sorted(d.name for d in (storage.metadata_dir / "engines").glob("*") if is_engine_name(d.name) and _has_records(d))


async def take_over(records: Records, storage: StorageConfig, engine: str, writer: str) -> bool:
    """Take over engine `engine`'s files unless that was done before; True when this call did it. Engine `writer`
    settles, expires and removes the checkpoints from then on."""
    directory = storage.engine_dir(engine)
    if not _has_records(directory) or await records.taken_over(engine):
        return False
    return await records.take_over(engine, writer, *await asyncio.to_thread(_load, directory, storage.checkpoint_base))


async def take_over_retired(records: Records, storage: StorageConfig, own: str, engines: Optional[EnginesTable]) -> None:
    """Take over, for `own` to write, the files of engines that start no more: not `own`, and in no engines table. One
    that still runs, or whose files cannot be read, stays `waiting`; it is no reason for this engine not to start."""
    for name in _engines_with_records(storage):
        if name == own or (engines is not None and engines.entry(name) is not None):
            continue
        try:
            with held_for_a_stopped_engine(storage, name):
                await take_over(records, storage, name, writer=own)
        except (EngineDirRefused, RecordsUnreadable) as exc:
            logger.error("The records of engine %s are not taken over, and lists answer 503 until they are: %s", name, exc)


async def waiting(records: Records, storage: StorageConfig) -> List[Path]:
    """The directories whose records are not taken over yet; at METADATA_DIR itself, an engine's start moves them first."""
    found = [storage.metadata_dir] if _has_records(storage.metadata_dir) else []
    for name in _engines_with_records(storage):
        if not await records.taken_over(name):
            found.append(storage.engine_dir(name))
    return found
