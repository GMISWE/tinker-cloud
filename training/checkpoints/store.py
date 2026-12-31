"""What the server knows about each checkpoint, and where its files are.

A ``tinker://<model_id>/<kind>/<name>`` URI is an identity, never a location. The record behind it names the directory,
relative to the model's:

    <checkpoint_base>/<model_id>/saves/<id>/<name>/   the files of one save; no other save ever writes there
    <checkpoint_base>/<model_id>/native/              the backend's private per-model area (Megatron --save, ...)

Backends receive resolved directories and own what goes inside them; they never see a URI.

An entry (``training.state.records``) holds up to two records: ``current``, the last save that ended, and ``saving``, a
save in flight. A save writes its own directory and touches nothing else. When it completes, one write makes it current
and drops the directory it replaces; when it fails, one write drops its own, and the checkpoint before it stands. So
no change has a half-way state to repair, and files and records cannot disagree for longer than a removal takes: a dropped
directory is removed ``REMOVE_AFTER_S`` later, and again on each pass until it is gone. The delay outlasts the second
of writes the state server may lose in a crash: a record that comes back still has its files. A directory that a load of
this engine reads stays until the load ends (``CheckpointStore.loading``).

While a save is in flight, reads of its name answer for it (pending). A completed record past its ``expires_at`` (the
client's ttl_seconds, or a later ``set_ttl``) reads as not found, and the sweep deletes it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from tinkercloud_state_client import StateRefused, StateUnavailable

from ..state.records import Records
from .kinds import CheckpointKind, CheckpointStatus

logger = logging.getLogger(__name__)

Record = Dict[str, Any]
SCHEME = "tinker://"
NATIVE_DIRNAME = "native"
SAVES_DIRNAME = "saves"
# where a release before `saves/` kept the bytes a save in flight was replacing (training.state.json_records)
REPLACED_DIRNAME = ".replaced"
EXPIRED_SWEEP_INTERVAL_S = 60.0
REMOVE_AFTER_S = 5.0
MAX_RECORD_NAME_BYTES = 255
KINDS_HELP = "|".join(k.value for k in CheckpointKind)


# --- errors: routers map these to status codes in one place (api.py) ---------

class CheckpointError(Exception):
    status_code = 500


class InvalidCheckpointPath(CheckpointError, ValueError):
    status_code = 400


class CheckpointNotFound(CheckpointError):
    status_code = 404


class CheckpointPending(CheckpointError):
    status_code = 425


class CheckpointFailed(CheckpointError):
    """A use of a checkpoint whose save failed."""
    # not 5xx: the SDK sends a 5xx again, for minutes, and the answer stays the same
    status_code = 400


class CheckpointFilesMissing(CheckpointError):
    """The server lost what it had saved."""
    status_code = 500


class CheckpointExists(CheckpointError):
    """A save names a checkpoint still being saved, or, without overwrite, one saved and not expired."""
    # not 409: the SDK sends a 409 again, and a repeated duplicate save cannot succeed
    status_code = 400


class CheckpointKindMismatch(CheckpointError):
    status_code = 400


# --- identity ----------------------------------------------------------------

def _segment(value: str, what: str) -> str:
    if not value or "/" in value or value in (".", "..") or "\x00" in value:
        raise InvalidCheckpointPath(f"invalid {what} {value!r}: one non-empty path segment")
    return value


@dataclass(frozen=True)
class CheckpointRef:
    """Identity of a checkpoint: which model, which kind, which name."""

    model_id: str
    kind: CheckpointKind
    name: str

    @classmethod
    def parse(cls, uri: str) -> "CheckpointRef":
        """``tinker://<model_id>/<kind>/<name>`` -> ref (kind: KINDS_HELP).

        Anything else -- a filesystem path, a bare ``tinker://<model>``, an
        unknown kind, extra segments -- is InvalidCheckpointPath."""
        if not isinstance(uri, str) or not uri.startswith(SCHEME):
            raise InvalidCheckpointPath(
                f"checkpoint path must be {SCHEME}<model_id>/<{KINDS_HELP}>/<name>, got {uri!r}")
        parts = uri[len(SCHEME):].split("/")
        if len(parts) != 3:
            raise InvalidCheckpointPath(
                f"checkpoint path must be {SCHEME}<model_id>/<{KINDS_HELP}>/<name>, got {uri!r}")
        model_id, kind, name = parts
        try:
            kind_v = CheckpointKind(kind)
        except ValueError:
            raise InvalidCheckpointPath(
                f"checkpoint kind must be one of {KINDS_HELP}, got {kind!r} in {uri!r}") from None
        return cls.make(model_id, kind_v, name)

    @classmethod
    def make(cls, model_id: str, kind: CheckpointKind, name: str) -> "CheckpointRef":
        ref = cls(_segment(model_id, "model_id"), CheckpointKind(kind), _segment(name, "checkpoint name"))
        if len(name.encode("utf-8")) > MAX_RECORD_NAME_BYTES:
            raise InvalidCheckpointPath(
                f"checkpoint name {name!r} exceeds {MAX_RECORD_NAME_BYTES} UTF-8 bytes")
        record_name = f"{ref.record_key}.json"
        if len(record_name.encode("utf-8")) > MAX_RECORD_NAME_BYTES:
            raise InvalidCheckpointPath(
                f"checkpoint name {name!r} would make record filename {record_name!r} exceed "
                f"{MAX_RECORD_NAME_BYTES} UTF-8 bytes")
        return ref

    @property
    def uri(self) -> str:
        return f"{SCHEME}{self.model_id}/{self.kind.value}/{self.name}"

    @property
    def record_key(self) -> str:
        return f"{self.kind.value}--{self.name}"

    def __str__(self) -> str:
        return self.uri


@dataclass(frozen=True)
class SaveTicket:
    """What a save in flight needs: its identity, the directory to fill and
    the counter value it was assigned; an ephemeral save has neither."""

    ref: CheckpointRef
    root: Optional[Path]
    step: Optional[int]
    record: Record   # what the entry holds while this save is in flight; no other save has an equal one


@dataclass(frozen=True)
class CheckpointSaveOptions:
    """Options carried from a save request to the store.

    `ttl_seconds=None` means no expiry. `overwrite=False` refuses pending or
    unexpired completed records; `overwrite=True` refuses a save still in
    flight. `user_metadata` replaces the old value.
    """

    ttl_seconds: Optional[int]
    overwrite: bool
    user_metadata: Optional[Dict[str, str]]


def is_expired(record: Dict[str, Any], now: Optional[datetime] = None) -> bool:
    """Records written before ttl support carry no expires_at: never expire.
    expires_at is an aware UTC ISO string; `now` must be aware too."""
    expires_at = record.get("expires_at")
    if expires_at is None:
        return False
    return (now or datetime.now(timezone.utc)) >= datetime.fromisoformat(expires_at)


def _blocks_save(record: Dict[str, Any]) -> bool:
    """Whether overwrite=False refuses a record.

    pending: yes; completed: until expiry; failed: no.
    """
    status = record["status"]
    return status == CheckpointStatus.PENDING.value or (
        status == CheckpointStatus.COMPLETED.value and not is_expired(record)
    )


def _expires_at(ttl_seconds: Optional[int]) -> Optional[str]:
    """``ttl_seconds`` from now as an aware UTC ISO string; None never expires."""
    if ttl_seconds is None:
        return None
    return (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()


def _settled(record: Record, status: CheckpointStatus, error: Optional[str], **changes: Any) -> Record:
    return {**record, "status": status.value, "error": error, "completed_at": datetime.utcnow().isoformat(), **changes}


def size_of(directory: Path) -> Optional[int]:
    """Bytes of the files under `directory`; None when it is not there."""
    if not directory.is_dir():
        return None
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(directory) for f in fs)


class Entry(NamedTuple):
    current: Optional[Record]
    saving: Optional[Record]

    @property
    def shown(self) -> Record:
        """What a read of the name answers for."""
        rec = self.saving or self.current
        assert rec is not None   # an entry with neither is removed, not written
        return rec


def entry_text(current: Optional[Record], saving: Optional[Record]) -> str:
    return json.dumps({"current": current, "saving": saving}, sort_keys=True)


def _entry(text: Optional[str]) -> Entry:
    return Entry(None, None) if text is None else Entry(**json.loads(text))


# --- reads -------------------------------------------------------------------

class CheckpointReader:
    """Reads the checkpoints of every engine. The gateway answers clients through it; the engine that owns a checkpoint
    changes it through `CheckpointStore`."""

    def __init__(self, base: Path, records: Records):
        self.base = Path(base)
        self.record_store = records

    def model_dir(self, model_id: str) -> Path:
        return self.base / _segment(model_id, "model_id")

    async def get(self, ref: CheckpointRef) -> Optional[Record]:
        text = await self.record_store.entry(ref.model_id, ref.record_key)
        return None if text is None else _entry(text).shown

    async def require(self, ref: CheckpointRef, kind: Optional[CheckpointKind] = None) -> Record:
        """The record of a completed checkpoint, or the error a client should see."""
        if kind is not None and ref.kind != kind:
            raise CheckpointKindMismatch(f"{ref.uri} is a {ref.kind.value} checkpoint; {kind.value} required")
        rec = await self.get(ref)
        if rec is None:
            raise CheckpointNotFound(f"Checkpoint not found: {ref.uri}")
        if rec["status"] == CheckpointStatus.PENDING.value:
            raise CheckpointPending(f"Checkpoint is still being created: {ref.uri}")
        if rec["status"] == CheckpointStatus.FAILED.value:
            raise CheckpointFailed(f"Checkpoint creation failed: {ref.uri}: {rec['error']}")
        if is_expired(rec):
            raise CheckpointNotFound(f"Checkpoint expired at {rec['expires_at']}: {ref.uri}")
        return rec

    def root(self, rec: Record) -> Path:
        """The directory a persistent record names."""
        return self.model_dir(rec["model_id"]) / rec["dir"]

    async def files(self, ref: CheckpointRef) -> Dict[str, Path]:
        """Regular files of a completed checkpoint, keyed by path relative to its root (what a per-file download serves)."""
        root = self.root(await self.require(ref))

        def walk() -> Dict[str, Path]:
            if not root.is_dir():
                raise CheckpointFilesMissing(f"Checkpoint is recorded as complete but its files are missing: {ref.uri}")
            return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}
        return await asyncio.to_thread(walk)

    async def training_run(self, ref: CheckpointRef) -> Record:
        """The record of the run that saved the checkpoint: written at every create, kept past unload."""
        run = await self.record_store.run(ref.model_id)
        if run is None:
            raise CheckpointNotFound(f"Training run {ref.model_id} of {ref.uri} not found")
        return run

    @staticmethod
    def optimizer_config(rec: Record) -> Record:
        """The optimizer family recorded with a checkpoint. A record without the field is from before it existed, when
        AdamW was the only family the server had."""
        return rec["optimizer_config"] if "optimizer_config" in rec else {"type": "adamw"}

    @staticmethod
    def _listed(models: Iterable[Dict[str, str]]) -> List[Record]:
        out = []
        for text in (text for entries in models for text in entries.values()):
            rec = _entry(text).shown
            if rec["ephemeral"] or (rec["status"] == CheckpointStatus.COMPLETED.value and is_expired(rec)):
                continue
            out.append(dict(rec, uri=CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"]).uri))
        return sorted(out, key=lambda r: (r["created_at"], r["uri"]), reverse=True)

    async def list(self, model_id: str) -> List[Record]:
        """Persistent records of a model, newest first, each with its uri. Expired completed ones are not listed."""
        return await asyncio.to_thread(self._listed, [await self.record_store.entries(model_id)])

    async def list_all(self) -> List[Record]:
        """`list` over every model."""
        # in a thread: reading ten thousand records takes 90 ms, which the event loop has other requests for
        return await asyncio.to_thread(self._listed, (await self.record_store.all_entries()).values())

    async def usage(self) -> Tuple[int, int]:
        """(count, bytes) over the completed persistent checkpoints of every model, expired ones included until swept.
        One a save in flight is about to replace still counts."""
        models = (await self.record_store.all_entries()).values()

        def total() -> Tuple[int, int]:
            sizes = [rec["size_bytes"] or 0 for entries in models for text in entries.values()
                     if (rec := _entry(text).current) is not None
                     and not rec["ephemeral"] and rec["status"] == CheckpointStatus.COMPLETED.value]
            return len(sizes), sum(sizes)
        return await asyncio.to_thread(total)


# --- the engine's writes -----------------------------------------------------

class CheckpointStore(CheckpointReader):
    """The checkpoints of one engine, their only writer."""

    def __init__(self, base: Path, records: Records, engine: str):
        super().__init__(base, records)
        self.engine = engine
        self._unrecorded: List[Callable[[], Awaitable[None]]] = []   # see _or_later
        self._loading: Counter[Path] = Counter()   # how many loads read each directory now

    def native_root(self, model_id: str) -> Path:
        """The backend's private per-model directory; created on demand."""
        p = self.model_dir(model_id) / NATIVE_DIRNAME
        p.mkdir(parents=True, exist_ok=True)
        return p

    async def _change(self, ref: CheckpointRef, change: Callable[[Entry], Entry], unused: Optional[str] = None) -> Entry:
        """Write what `change` makes of the entry, and drop each directory only the old one names, and `unused` where
        the new one does not name it; returns the old.
        `change` runs again when the entry changed since it was read. Raising from it writes nothing."""
        sent: Optional[Tuple[Entry, Optional[str]]] = None   # what the entry was, and what this call sent to replace it
        while True:
            text = await self.record_store.entry(ref.model_id, ref.record_key)
            if sent is not None and text == sent[1]:
                return sent[0]   # it was written, and the answer lost
            old = _entry(text)
            new = change(old)
            drop = [f"{ref.model_id}/{d}" for d in {*_dirs(old), unused} - {None, *_dirs(new)}]
            if new == old and not drop:
                return old
            sent = old, None if new == Entry(None, None) else entry_text(*new)
            if await self.record_store.replace_entry(ref.model_id, ref.record_key, text, sent[1], engine=self.engine, drop=drop):
                return old

    async def begin_save(
        self,
        model_id: str,
        kind: CheckpointKind,
        name: str,
        *,
        options: CheckpointSaveOptions,
        persist: bool = True,
        weight_version: Optional[int] = None,
        optimizer_config: Dict[str, Any],
    ) -> SaveTicket:
        """Record a save in flight and hand back where to write. An existing live name is refused unless overwrite is
        true. ``optimizer_config`` is the model's optimizer family record."""
        ref = CheckpointRef.make(model_id, kind, name)
        await self.record_failures()   # a save whose failure waits to be recorded would refuse this one
        step = await self.record_store.next_step(model_id) if persist else None
        saving = {
            "model_id": ref.model_id, "kind": ref.kind.value, "name": ref.name,
            "status": CheckpointStatus.PENDING.value, "step": step, "ephemeral": not persist,
            "weight_version": weight_version, "error": None, "completed_at": None,
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": _expires_at(options.ttl_seconds), "user_metadata": options.user_metadata,
            "optimizer_config": optimizer_config, "size_bytes": None,
            "dir": f"{SAVES_DIRNAME}/{uuid.uuid4().hex}/{name}" if persist else None,
        }

        def begin(entry: Entry) -> Entry:
            if entry.saving is not None:
                raise CheckpointExists(f"Checkpoint is still being saved: {ref.uri}" if options.overwrite
                                       else f"Checkpoint already exists: {ref.uri}")
            if not options.overwrite and entry.current is not None and _blocks_save(entry.current):
                raise CheckpointExists(f"Checkpoint already exists: {ref.uri}")
            return Entry(entry.current, saving)
        ticket = SaveTicket(ref=ref, root=self.root(saving) if persist else None, step=step, record=saving)
        try:
            await self._change(ref, begin)
        except BaseException as e:
            if not isinstance(e, CheckpointError):   # no answer, or cancelled: the record may be there, with no save behind it
                await self.try_fail(ticket, "the save did not start")
            raise
        if ticket.root is not None:
            try:
                await asyncio.to_thread(ticket.root.mkdir, parents=True)
            except OSError as e:
                await self.try_fail(ticket, f"the checkpoint's directory could not be made: {e.strerror or type(e).__name__}")
                raise
        return ticket

    async def complete(self, ticket: SaveTicket) -> Record:
        """The save finished: it is the checkpoint now. Returns its record."""
        size = None
        if ticket.root is not None:
            size = await asyncio.to_thread(size_of, ticket.root)
            if size is None:
                raise FileNotFoundError(f"the save of {ticket.ref.uri} left no directory")
        done = _settled(ticket.record, CheckpointStatus.COMPLETED, None, size_bytes=size)

        def finish(entry: Entry) -> Entry:
            if entry.saving != ticket.record:
                raise CheckpointNotFound(f"no save in flight for {ticket.ref.uri}")
            return Entry(done, None)
        await self._change(ticket.ref, finish)
        return done

    async def fail(self, ticket: SaveTicket, error: str) -> None:
        """The save will not complete. The checkpoint it would have replaced stands; without one the name reads failed.
        A save that is not in flight changes nothing: its complete() may have been written though the answer was lost."""
        await self._fail(ticket.ref, ticket.record, error)

    async def _fail(self, ref: CheckpointRef, saving: Record, error: str) -> None:
        def undo(entry: Entry) -> Entry:
            if entry.saving != saving:
                return entry
            return Entry(entry.current or _settled(saving, CheckpointStatus.FAILED, error, dir=None), None)
        # a state server that crashed may have lost the record of this save, but not its files
        await self._change(ref, undo, unused=saving["dir"])

    async def try_fail(self, ticket: SaveTicket, error: str) -> None:
        """`fail` while another error is on its way to the client, which this one must not replace. Where the state server
        does not take it, `sweep_forever` tries again; until then the name reads as pending."""
        await self._or_later(f"the save of {ticket.ref.uri} failed", lambda: self.fail(ticket, error))

    async def drop_run(self, run: Record) -> None:
        """Remove the record of a run whose create failed, if it was written; tried again as in `try_fail`."""
        await self._or_later(f"the create of {run['model_id']} failed", lambda: self.record_store.delete_run(run))

    async def _or_later(self, what: str, write: Callable[[], Awaitable[None]]) -> None:
        try:
            await write()
        except (StateUnavailable, StateRefused):
            logger.exception("Could not record that %s; it is tried again", what)
            self._unrecorded.append(write)

    async def record_failures(self) -> None:
        """Record the failures the state server did not take, each whatever becomes of the others: a full server refuses
        some writes and takes others. What it does not take now stays for the next call."""
        for write in list(self._unrecorded):
            try:
                await write()
            except (StateUnavailable, StateRefused) as e:
                logger.warning("A failure is still not recorded (%s); it is tried again", e)
                continue
            if write in self._unrecorded:   # the upkeep and a request may both be at it
                self._unrecorded.remove(write)

    async def set_ttl(self, ref: CheckpointRef, ttl_seconds: Optional[int]) -> bool:
        """Expire a persistent checkpoint ``ttl_seconds`` from now, or never (None). A save in flight raises
        CheckpointPending. False when there is nothing to set it on: no record, an ephemeral one, or one already past
        its expires_at (it reads as gone)."""
        def expire(entry: Entry) -> Entry:
            if entry.saving is not None and not entry.saving["ephemeral"]:
                raise CheckpointPending(f"Checkpoint is still being created, so its TTL cannot be changed yet: {ref.uri}")
            if entry.current is None or entry.current["ephemeral"] or is_expired(entry.current):
                raise CheckpointNotFound(ref.uri)
            return Entry({**entry.current, "expires_at": _expires_at(ttl_seconds)}, None)
        await self.record_failures()
        try:
            await self._change(ref, expire)
        except CheckpointNotFound:
            return False
        return True

    async def delete(self, ref: CheckpointRef) -> bool:
        """Remove the record; its files go in the background. False when there is none. A checkpoint still being saved is
        refused (CheckpointPending). A backend's private artifacts under native/ are not touched."""
        def remove(entry: Entry) -> Entry:
            if entry.saving is not None:
                raise CheckpointPending(f"Checkpoint is still being created, so it cannot be deleted yet: {ref.uri}")
            return Entry(None, None)
        await self.record_failures()
        deleted = (await self._change(ref, remove)).current is not None
        if deleted:
            logger.info("Deleted checkpoint %s", ref.uri)
        return deleted

    async def release_model(self, model_id: str) -> int:
        """The model is gone from the server: drop its ephemeral records and its counter (it saves no more).
        Persistent checkpoints and native/ stay -- a client resumes from them after its training client is deleted."""
        n = 0
        for text in (await self.record_store.entries(model_id)).values():
            rec = _entry(text).shown
            if rec["ephemeral"]:
                await self._change(CheckpointRef.make(model_id, rec["kind"], rec["name"]), lambda _: Entry(None, None))
                n += 1
        await self.record_store.drop_counter(model_id)
        return n

    # in the background -------------------------------------------------------

    async def fail_unfinished(self) -> int:
        """Boot, before any save starts: a save in flight when the process died never finished."""
        n = 0
        for model_id, entries in (await self.record_store.all_entries(self.engine)).items():
            for text in entries.values():
                saving = _entry(text).saving
                if saving is not None:
                    ref = CheckpointRef.make(model_id, saving["kind"], saving["name"])
                    # a full state server refuses this, and only a started engine frees it
                    await self._or_later(f"the save of {ref.uri} did not end", partial(
                        self._fail, ref, saving, "server restarted while the save was in flight"))
                    n += 1
        return n

    async def sweep_expired(self) -> int:
        """Delete this engine's expired checkpoints."""
        n = 0
        for model_id, entries in (await self.record_store.all_entries(self.engine)).items():
            for text in entries.values():
                current, saving = _entry(text)
                if saving is None and current is not None and is_expired(current):
                    ref = CheckpointRef.make(model_id, current["kind"], current["name"])
                    expired = Entry(current, None)
                    # a save or a TTL change since the read above keeps it
                    old = await self._change(ref, lambda entry, expired=expired: Entry(None, None) if entry == expired else entry)
                    n += old == expired
        if n:
            logger.info("Deleted %d expired checkpoint(s)", n)
        return n

    async def remove_dropped(self, older_than_s: float = REMOVE_AFTER_S) -> int:
        """Remove the directories dropped more than `older_than_s` ago. One that a load reads, or that cannot be removed,
        is tried again on the next pass."""
        n = 0
        for path in await self.record_store.trash(self.engine, older_than_s):
            if self.base / path in self._loading:
                continue
            try:
                await asyncio.to_thread(self._remove, self.base / path)
            except OSError as e:   # one line each pass, not a traceback
                logger.warning("Could not remove %s (%s); the next pass tries again", path, e)
                continue
            await self.record_store.trash_removed(self.engine, path)
            n += 1
        return n

    @staticmethod
    def _remove(directory: Path) -> None:
        if directory.exists():
            shutil.rmtree(directory)
        if directory.parent.parent.name == SAVES_DIRNAME and directory.parent.exists():
            directory.parent.rmdir()   # saves/<id>, which held this one directory

    async def sweep_forever(self) -> None:
        """Delete what expired every EXPIRED_SWEEP_INTERVAL_S; every REMOVE_AFTER_S, remove dropped directories and record
        the failures the state server did not take. A step that fails holds up no other: a full state server refuses
        to record a failure, and a deletion is what frees it."""
        loop = asyncio.get_running_loop()
        next_expiry = loop.time()
        while True:
            steps: List[Callable[[], Awaitable[Any]]] = [self.remove_dropped, self.record_failures]
            if loop.time() >= next_expiry:
                next_expiry = loop.time() + EXPIRED_SWEEP_INTERVAL_S
                steps.insert(0, self.sweep_expired)
            for step in steps:
                try:
                    await step()
                except (StateUnavailable, StateRefused) as e:
                    logger.warning("Checkpoint upkeep stopped short (%s); the next pass tries again", e)
                except Exception:   # nothing else expires a checkpoint or frees a directory until the next start
                    logger.exception("Checkpoint upkeep stopped short; the next pass tries again")
            await asyncio.sleep(REMOVE_AFTER_S)

    # what a training load may read --------------------------------------------

    async def resolve_resume(self, ref: CheckpointRef, optimizer: bool) -> Record:
        """The record of a checkpoint a training load (load_weights, into a model or a new one) may read: a weights
        checkpoint, or, weights only, a LoRA run's sampler_weights checkpoint. Tinker's docs: "A LoRA sampler checkpoint
        can also start a new training run with `create_training_client_from_state`, with weights only. Loading one with the
        optimizer returns `400`, and so does loading a full fine-tune sampler checkpoint." A persistent sampler save
        writes what save_state writes (both are the backend's save_checkpoint with persist=True); an ephemeral one
        writes nothing."""
        if ref.kind is not CheckpointKind.SAMPLER_WEIGHTS:
            return await self.require(ref, kind=CheckpointKind.WEIGHTS)
        rec = await self.require(ref)
        if optimizer:
            raise CheckpointKindMismatch(f"{ref.uri} is a sampler_weights checkpoint, which loads weights only: "
                                         "load it with optimizer=false")
        if rec["ephemeral"]:
            raise CheckpointKindMismatch(f"{ref.uri} is an ephemeral sampler save, which holds no weights to load")
        if not (await self.training_run(ref))["is_lora"]:
            raise CheckpointKindMismatch(f"{ref.uri} is a full fine-tune's sampler_weights checkpoint: "
                                         "only a LoRA one starts a run")
        return rec

    @asynccontextmanager
    async def loading(self, ref: CheckpointRef, optimizer: bool) -> AsyncIterator[Path]:
        """The directory of a checkpoint `resolve_resume` allows, for one load to read. Its files stay until the block
        ends, though the checkpoint is deleted, replaced or expires: the load may wait in its backend's queue for longer
        than REMOVE_AFTER_S."""
        root = self.root(await self.resolve_resume(ref, optimizer))
        self._loading[root] += 1
        try:
            yield root
        finally:
            self._loading -= Counter([root])   # drops a count that reaches zero


def _dirs(entry: Entry) -> Sequence[str]:
    return [rec["dir"] for rec in entry if rec is not None and rec["dir"] is not None]
