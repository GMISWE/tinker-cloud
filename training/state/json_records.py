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

from tinkercloud_state_client import StateRefused

from ..checkpoints.kinds import CheckpointStatus
from ..checkpoints.store import REPLACED_DIRNAME, CheckpointRef, entry_text, is_expired, size_of
from ..config import EnginesTable, StorageConfig, is_engine_name
from ..models.responses import TrainingRunResponse
from ..storage.engine_dir import EngineDirRefused, held_for_a_stopped_engine
from .records import Records


logger = logging.getLogger(__name__)


class RecordsUnreadable(RuntimeError):
    """Files that hold no record; the message names each. Taking over the others would lose these without a word."""


def _each(paths: Iterable[Path], bad: List[str], take: Callable[[Path, Dict[str, Any]], None]) -> None:
    """`take` each file's record; a file that holds none, or one that lacks what a record has, goes to `bad`."""
    for path in sorted(paths):
        try:
            doc = json.loads(path.read_text())
            if not isinstance(doc, dict):
                raise TypeError(f"a JSON {type(doc).__name__}, not an object")
            take(path, doc)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
            bad.append(f"{path} ({type(exc).__name__}: {exc})")


def _check(rec: Dict[str, Any]) -> None:
    """Raises where a checkpoint record lacks what a read of it needs: a list with one such record in it fails whole."""
    CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
    CheckpointStatus(rec["status"])
    datetime.fromisoformat(rec["created_at"])
    is_expired(rec)
    if rec.get("replaces") is not None:   # absent on a record of no overwrite in flight
        _check(rec["replaces"])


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
        TrainingRunResponse(**{**doc, "last_checkpoint": None, "last_sampler_checkpoint": None, "user_metadata": None})
        runs[path.stem] = doc

    def checkpoint(path: Path, doc: Dict[str, Any]) -> None:
        model_id = path.parent.name
        if path.stem != "counter":
            if "kind" not in doc and "path" in doc:   # the layout before `kind` and `name`, which no list has shown since
                return
            _check(doc)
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


def _engines(storage: StorageConfig) -> List[str]:
    """Every engine that has a directory. One no engine can be named after, such as a copy `<name>.bak`, is none's."""
    return sorted(d.name for d in (storage.metadata_dir / "engines").glob("*") if is_engine_name(d.name) and d.is_dir())


def _written_after(directory: Path, at: float) -> List[Path]:
    paths = [*(directory / "training_runs").glob("*.json"), *(directory / "checkpoints").glob("*/*.json")]
    return sorted(path for path in paths if path.name != "counter.json" and path.stat().st_mtime > at)


async def take_over(records: Records, storage: StorageConfig, engine: str) -> bool:
    """Take over engine `engine`'s files unless that was done before; True when this call did it."""
    directory = storage.engine_dir(engine)
    if not _has_records(directory):
        return False
    at = await records.taken_over(engine)
    if at is not None:
        later = await asyncio.to_thread(_written_after, directory, at)
        if later:
            logger.error("An earlier release wrote %d record file(s) after this engine's were taken over; what it added or changed "
                         "in them is not served: %s",
                         len(later), ", ".join(map(str, later[:20])))
        return False
    return await records.take_over(engine, *await asyncio.to_thread(_load, directory, storage.checkpoint_base))


async def take_over_retired(records: Records, storage: StorageConfig, own: str, engines: Optional[EnginesTable]) -> None:
    """Take over, for engine `own` to write, what engines that start no more left, in files or in the state server: not
    `own`, and in no engines table. Without it nobody settles their unfinished saves or removes what expired. One that
    still runs, whose files cannot be read, or that a full state server has no room for, is left to the next start; it is
    no reason for this engine not to start."""
    for name in _engines(storage):
        if name == own or (engines is not None and engines.entry(name) is not None):
            continue
        try:
            with held_for_a_stopped_engine(storage, name):
                await take_over(records, storage, name)
                adopted = await records.adopt(name, own)
            if adopted:
                logger.info("This engine keeps the checkpoints of %d model(s) of engine %s from now on", adopted, name)
        except (EngineDirRefused, RecordsUnreadable, StateRefused) as exc:   # StateRefused: its memory is full
            logger.error("What engine %s left is not taken over; the next start of an engine tries again, and lists answer 503 "
                         "while files of it wait: %s", name, exc)


async def waiting(records: Records, storage: StorageConfig) -> List[Path]:
    """The directories whose records are not taken over yet; at METADATA_DIR itself, an engine's start moves them first."""
    def with_records() -> Tuple[bool, List[str]]:
        return _has_records(storage.metadata_dir), [n for n in _engines(storage) if _has_records(storage.engine_dir(n))]
    moves_first, engines = await asyncio.to_thread(with_records)   # the directory may be on a network volume
    taken = await asyncio.gather(*(records.taken_over(name) for name in engines))
    return [*([storage.metadata_dir] if moves_first else []),
            *(storage.engine_dir(name) for name, at in zip(engines, taken) if at is None)]
