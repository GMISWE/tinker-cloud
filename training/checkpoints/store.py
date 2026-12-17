"""Where a checkpoint lives, and what the server knows about it.

A ``tinker://<model_id>/<kind>/<name>`` URI is an identity, never a location.
The store is the only module that turns that identity into a directory, mints
the per-model save counter, and records what happened to each save:

    <checkpoint_base>/<model_id>/weights/<name>/           kind=weights
    <checkpoint_base>/<model_id>/sampler_weights/<name>/   kind=sampler_weights
    <checkpoint_base>/<model_id>/external_weights/<name>/  kind=external_weights
                                                           (HF-format export,
                                                           served file by file)
    <checkpoint_base>/<model_id>/native/                   the backend's private
                                                           per-model area
                                                           (Megatron --save, ...)
    <checkpoint_base>/<model_id>/.replaced/<id>/           a checkpoint a save in
                                                           flight replaces

Backends receive resolved directories (``root``, ``native_root``) and own what
goes inside them; they never see a URI. Records hold identity, status, the
counter value and the served weight version -- not a path -- so a record and
the bytes can never disagree about where the bytes are.

Records live under MetadataStorage as ``<kind>--<name>.json`` per model,
beside ``counter.json`` (``{"step": N}``), the last counter value handed out;
it outlives the saves it numbered and goes when the model is released. A
save is ``pending`` between ``begin_save`` and ``complete``/``fail``; a read
through ``require`` refuses anything but ``completed``, and a completed record
past its ``expires_at`` (the client's ttl_seconds, or a later ``set_ttl``) reads
as not found. Expired records and bytes are swept in the background. A save
under the name of an existing checkpoint keeps that checkpoint's record in its
own and its bytes under ``<model_id>/.replaced/`` until it completes; one that
fails puts both back. Pending rows left behind by a crash fail the same way at
boot (``sweep_pending``); one whose rollback fails again stays pending, and the
next read, save, delete or TTL change of its name retries it.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..storage.metadata import MetadataReadError, MetadataStorage

logger = logging.getLogger(__name__)

SCHEME = "tinker://"
NATIVE_DIRNAME = "native"
# <model_id>/.replaced/<id>: the bytes of a checkpoint a save in flight replaces. No ref names it: a ref's root is
# <model_id>/<kind>/<name>.
REPLACED_DIRNAME = ".replaced"
# the error of a save whose rollback is finished by a later fail() than its own
ABANDONED_SAVE = "previous save did not finish"
EXPIRED_SWEEP_INTERVAL_S = 60.0
MAX_RECORD_NAME_BYTES = 255
MAX_RECORDS_PER_MODEL = 100000   # what one listing of a model's metadata directory reads
# The per-model counter's record, beside the "<kind>--<name>" records: it outlives every save it
# numbered, so a deleted or expired save's counter is never handed out again.
COUNTER_RECORD = "counter"


class CheckpointKind(str, Enum):
    WEIGHTS = "weights"
    SAMPLER_WEIGHTS = "sampler_weights"
    EXTERNAL_WEIGHTS = "external_weights"


KINDS_HELP = "|".join(k.value for k in CheckpointKind)


class CheckpointStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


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
    status_code = 500


class CheckpointExists(CheckpointError):
    """A save names a checkpoint still being saved, or, without overwrite, one saved and not expired."""
    # not 409: the SDK sends a 409 again, and a repeated duplicate save cannot succeed
    status_code = 400


class CheckpointDeleteFailed(CheckpointError):
    """The files under a checkpoint could not be removed; the record stays so the delete can be retried."""
    status_code = 500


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
    the counter value it was assigned (None for an ephemeral save)."""

    ref: CheckpointRef
    root: Path
    step: Optional[int]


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


def _settled(record: Dict[str, Any], status: CheckpointStatus, error: Optional[str]) -> Dict[str, Any]:
    """A pending record as `status`, without what it carried for its save (begin_save)."""
    out = {k: v for k, v in record.items() if k not in ("replaces", "replaced_root")}
    out.update(status=status.value, error=error, completed_at=datetime.utcnow().isoformat())
    return out


def _discard_replaced(path: Path) -> None:
    """Only unreferenced bytes: a cleanup error must not fail a completed save or the next boot."""
    try:
        if path.exists():
            shutil.rmtree(path)
    except OSError as e:
        logger.warning("Could not remove replaced checkpoint bytes at %s: %s", path, e)


def _discard_unheld(replaced: Path, held: Set[str]) -> None:
    """The bytes under a model's .replaced/ that no pending record names (`held`: their replaced_root), best
    effort as _discard_replaced: a rollback still to be retried puts its bytes back from there."""
    if not held:
        _discard_replaced(replaced)
        return
    try:
        leftovers = [path for path in replaced.iterdir() if path.name not in held]
    except OSError as e:
        logger.warning("Could not list replaced checkpoint bytes at %s: %s", replaced, e)
        return
    for path in leftovers:
        _discard_replaced(path)


# --- store -------------------------------------------------------------------

class CheckpointStore:
    def __init__(self, base: Path, metadata: MetadataStorage):
        self.base = Path(base)
        self.metadata = metadata
        self._in_flight: set[CheckpointRef] = set()

    # layout ------------------------------------------------------------------

    def model_dir(self, model_id: str) -> Path:
        return self.base / _segment(model_id, "model_id")

    def root(self, ref: CheckpointRef) -> Path:
        return self.model_dir(ref.model_id) / ref.kind.value / ref.name

    def native_root(self, model_id: str) -> Path:
        """The backend's private per-model directory; created on demand."""
        p = self.model_dir(model_id) / NATIVE_DIRNAME
        p.mkdir(parents=True, exist_ok=True)
        return p

    # records -----------------------------------------------------------------

    def get(self, ref: CheckpointRef) -> Optional[Dict[str, Any]]:
        return self.metadata.load_checkpoint(ref.model_id, ref.record_key)

    def _write(self, ref: CheckpointRef, record: Dict[str, Any]) -> None:
        self.metadata.save_checkpoint(ref.model_id, ref.record_key, record)

    def records(self, model_id: str) -> List[Dict[str, Any]]:
        out = []
        for rec in self.metadata.list_checkpoints(model_id, limit=MAX_RECORDS_PER_MODEL):
            if "kind" in rec and "name" in rec:  # this store's records only
                out.append(rec)
        return out

    def next_step(self, model_id: str) -> int:
        """Monotonic per model: one past the largest counter ever assigned,
        failed and deleted saves included, so a backend's counter-named
        native artifact is never overwritten by a later save. A model saved
        before the counter record existed counts from its records' steps."""
        steps = [int(r["step"]) for r in self.records(model_id) if r.get("step") is not None]
        counter = self.metadata.load_checkpoint(model_id, COUNTER_RECORD, missing_ok=True)   # raises on a corrupt file
        if counter is not None:
            steps.append(int(counter["step"]))
        return max(steps, default=0) + 1

    # lifecycle ---------------------------------------------------------------

    def _abandoned(self, ref: CheckpointRef, rec: Optional[Dict[str, Any]]) -> bool:
        """A pending record no writer in this engine holds: its save's rollback did not finish (an error
        in fail(), or a crash), so the name stays pending until a fail() does. Only a ticket still held
        by a writer can settle its own pending record."""
        return rec is not None and rec["status"] == CheckpointStatus.PENDING.value and ref not in self._in_flight

    def _before_change(self, ref: CheckpointRef) -> Optional[Dict[str, Any]]:
        """Retry an interrupted rollback before changing the name; if it fails again, so does the change."""
        rec = self.get(ref)
        if self._abandoned(ref, rec):
            self.fail(ref, ABANDONED_SAVE)
            return self.get(ref)
        return rec

    def begin_save(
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
        """Record a pending save and hand back where to write. An existing
        live name is refused unless overwrite is true. A persistent save
        under the name of an existing checkpoint keeps that checkpoint's
        record in its own (``replaces``) and moves its bytes aside, under
        ``.replaced/<replaced_root>``, until the save completes or fails. The
        replaced checkpoint's counter value is not reused.
        ``optimizer_config`` is the model's optimizer family record."""
        ref = CheckpointRef.make(model_id, kind, name)
        existing = self._before_change(ref)
        if not options.overwrite and existing is not None and _blocks_save(existing):
            raise CheckpointExists(f"Checkpoint already exists: {ref.uri}")
        if existing is not None and existing["status"] == CheckpointStatus.PENDING.value:
            # a model's saves run one at a time (services/ordering.py), so this is a caller's bug; the save in
            # flight would settle this save's record
            raise CheckpointExists(f"Checkpoint is still being saved: {ref.uri}")
        root = self.root(ref)
        step = self.next_step(model_id) if persist else None
        if persist:
            # Miles names native artifacts after this step even if the save later rolls back.
            self.metadata.save_checkpoint(model_id, COUNTER_RECORD, {"step": step})
        kept = uuid.uuid4().hex if persist and existing is not None and root.exists() else None
        # written before the bytes move, so a crash in between leaves fail() what to put back
        self._write(ref, {
            "model_id": ref.model_id, "kind": ref.kind.value, "name": ref.name,
            "status": CheckpointStatus.PENDING.value, "step": step, "ephemeral": not persist,
            "weight_version": weight_version, "error": None, "completed_at": None,
            "expires_at": _expires_at(options.ttl_seconds), "user_metadata": options.user_metadata,
            "optimizer_config": optimizer_config, "replaces": existing if persist else None, "replaced_root": kept,
        })
        if persist:
            try:
                if kept is not None:
                    aside = self._replaced_dir(ref.model_id, kept)
                    aside.parent.mkdir(parents=True, exist_ok=True)
                    root.rename(aside)
                elif root.exists():
                    shutil.rmtree(root)   # bytes no record names
                root.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                self.try_fail(ref, f"the checkpoint's directory could not be prepared: {e.strerror or type(e).__name__}")
                raise
        self._in_flight.add(ref)
        return SaveTicket(ref=ref, root=root, step=step)

    def _replaced_dir(self, model_id: str, kept: str) -> Path:
        return self.model_dir(model_id) / REPLACED_DIRNAME / kept

    def optimizer_config(self, ref: CheckpointRef) -> Dict[str, Any]:
        """The optimizer family recorded with a checkpoint, as weights_info
        echoes it. Every record this store writes carries the field; one
        without it is from before the field existed, when AdamW was the only
        family the server had. Raises KeyError for an unknown ref."""
        rec = self.get(ref)
        if rec is None:
            raise KeyError(f"no checkpoint record for {ref.uri}")
        if "optimizer_config" not in rec:
            return {"type": "adamw"}
        return rec["optimizer_config"]

    def complete(self, ref: CheckpointRef) -> None:
        """The save finished: its record says so, and the bytes of the
        checkpoint it replaced, kept aside since begin_save, go."""
        rec = self._end_save(ref)
        self._write(ref, _settled(rec, CheckpointStatus.COMPLETED, None))
        kept = rec.get("replaced_root")   # absent on a record written before the field: nothing was kept
        if kept is not None:
            _discard_replaced(self._replaced_dir(ref.model_id, kept))

    def try_fail(self, ref: CheckpointRef, error: str) -> bool:
        """Roll back while handling an error without masking the original exception. False when the
        rollback did not finish: the record stays pending (_abandoned)."""
        try:
            self.fail(ref, error)
            return True
        except Exception:
            logger.exception("Could not roll back %s; the next read, save, delete or TTL change of it retries", ref.uri)
            return False

    def fail(self, ref: CheckpointRef, error: str) -> None:
        """The save will not complete. One that replaced a checkpoint puts
        that checkpoint back as it was: its bytes at the root in place of the
        save's, and its record. Any other save is marked failed, its partial
        bytes left under the root. Repeating it after a crash part way through
        it, or through begin_save, ends the same (sweep_pending)."""
        rec = self._end_save(ref)
        replaced = rec.get("replaces")   # absent on a record written before the field: nothing to put back
        if replaced is None:
            self._write(ref, _settled(rec, CheckpointStatus.FAILED, error))
            return
        root, kept = self.root(ref), rec["replaced_root"]
        aside = None if kept is None else self._replaced_dir(ref.model_id, kept)
        # kept bytes that are not aside are at the root: begin_save had not moved them, or a fail() before this one
        # had moved them back
        if aside is None or aside.exists():
            if root.exists():
                shutil.rmtree(root)   # the save's bytes
            if aside is not None:
                aside.rename(root)
        self._write(ref, replaced)

    def _end_save(self, ref: CheckpointRef) -> Dict[str, Any]:
        # The writer has stopped even if reading or settling its record now fails.
        self._in_flight.discard(ref)
        rec = self.get(ref)
        if rec is None:
            raise CheckpointNotFound(f"no record for {ref.uri}")
        return rec

    def set_ttl(self, ref: CheckpointRef, ttl_seconds: Optional[int]) -> bool:
        """Expire a persistent checkpoint ``ttl_seconds`` from now, or never
        (None). A save in flight raises CheckpointPending: rollback would lose
        the change. False when there is nothing to set it on: no record, an
        ephemeral one, or one already past its expires_at (it reads as gone)."""
        rec = self._before_change(ref)
        if rec is None or rec["ephemeral"]:
            return False
        if rec["status"] == CheckpointStatus.PENDING.value:
            raise CheckpointPending(f"Checkpoint is still being created, so its TTL cannot be changed yet: {ref.uri}")
        if is_expired(rec):
            return False
        rec["expires_at"] = _expires_at(ttl_seconds)
        self._write(ref, rec)
        return True

    def sweep_pending(self) -> int:
        """Boot, before any save starts: a save that was in flight when the
        process died never finished, so it fails (``fail``), and a checkpoint
        it replaced comes back. A rollback that fails is logged and its record
        left pending (``try_fail``), for the next read or change of the name to
        retry; the boot goes on. For models this engine still has records for,
        retry cleanup of .replaced/ bytes left by completed saves, keeping
        those a pending record still names. Returns the rollbacks that finished."""
        n = 0
        for model_id in self.model_ids():
            try:
                recs = self.records(model_id)
            except MetadataReadError as e:
                logger.error("Skipping pending sweep for %s: %s", model_id, e)
                continue
            held: Set[str] = set()
            for rec in recs:
                if rec["status"] == CheckpointStatus.PENDING.value:
                    ref = CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
                    if self.try_fail(ref, "server restarted while the save was in flight"):
                        n += 1
                    elif rec.get("replaced_root") is not None:
                        held.add(rec["replaced_root"])
            _discard_unheld(self.model_dir(model_id) / REPLACED_DIRNAME, held)
        return n

    def sweep_expired(self) -> int:
        """Remove expired terminal checkpoints and their bytes."""
        n = 0
        now = datetime.now(timezone.utc)
        for model_id in self.model_ids():
            try:
                recs = self.records(model_id)
            except MetadataReadError as e:
                logger.error("Skipping expired sweep for %s: %s", model_id, e)
                continue
            for rec in recs:
                if rec["status"] != CheckpointStatus.PENDING.value and is_expired(rec, now):
                    ref = CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
                    try:
                        if self.delete(ref):
                            n += 1
                    except CheckpointDeleteFailed as e:
                        # delete() has already logged the full error. A stuck checkpoint is retried every sweep, so
                        # this is one line each time and not a traceback.
                        logger.warning("Could not delete expired checkpoint %s (%s); the next sweep retries it", ref.uri, e)
        return n

    async def sweep_forever(self) -> None:
        """sweep_expired now, then every EXPIRED_SWEEP_INTERVAL_S."""
        while True:
            n = self.sweep_expired()
            if n:
                logger.info("Deleted %d expired checkpoint(s)", n)
            await asyncio.sleep(EXPIRED_SWEEP_INTERVAL_S)

    # reads -------------------------------------------------------------------

    def require(self, ref: CheckpointRef, kind: Optional[CheckpointKind] = None) -> Path:
        """The root of a completed checkpoint, or the error a client should see."""
        if kind is not None and ref.kind != kind:
            raise CheckpointKindMismatch(f"{ref.uri} is a {ref.kind.value} checkpoint; {kind.value} required")
        rec = self.get(ref)
        if self._abandoned(ref, rec):   # retried here too, or the name would answer 425 until its next change
            try:
                self.fail(ref, ABANDONED_SAVE)
                rec = self.get(ref)
            except (OSError, MetadataReadError, CheckpointError) as e:   # one line per read, not a traceback
                logger.warning("Could not roll back %s (%s); it stays pending and the next read retries it", ref.uri, e)
        if rec is None:
            raise CheckpointNotFound(f"Checkpoint not found: {ref.uri}")
        status = rec["status"]
        if status == CheckpointStatus.PENDING.value:
            raise CheckpointPending(f"Checkpoint is still being created: {ref.uri}")
        if status == CheckpointStatus.FAILED.value:
            if rec.get("delete_failed"):
                raise CheckpointFailed(f"Checkpoint is partly deleted and cannot be used: {ref.uri}: {rec.get('error')}")
            raise CheckpointFailed(f"Checkpoint creation failed: {ref.uri}: {rec.get('error')}")
        if is_expired(rec):
            raise CheckpointNotFound(f"Checkpoint expired at {rec['expires_at']}: {ref.uri}")
        return self.root(ref)

    def files(self, ref: CheckpointRef, kind: Optional[CheckpointKind] = None) -> Dict[str, Path]:
        """Regular files of a completed checkpoint, keyed by path relative to
        its root (what a per-file download serves)."""
        root = self.require(ref, kind=kind)
        return {
            str(p.relative_to(root)): p
            for p in sorted(root.rglob("*")) if p.is_file()
        }

    def training_run(self, ref: CheckpointRef) -> Dict[str, Any]:
        """The record of the run that saved the checkpoint: written at every create, kept past unload."""
        run = self.metadata.load_training_run(ref.model_id)
        if run is None:
            raise CheckpointNotFound(f"Training run {ref.model_id} of {ref.uri} not found")
        return run

    def resolve_resume(self, ref: CheckpointRef, optimizer: bool) -> Path:
        """The root a training load (load_weights, into a model or a new one) may read: a weights checkpoint, or,
        weights only, a LoRA run's sampler_weights checkpoint. Tinker's docs: "A LoRA sampler checkpoint can also
        start a new training run with `create_training_client_from_state`, with weights only. Loading one with the
        optimizer returns `400`, and so does loading a full fine-tune sampler checkpoint." A persistent sampler save
        writes what save_state writes (both are the backend's save_checkpoint with persist=True); an ephemeral one
        writes nothing."""
        if ref.kind is not CheckpointKind.SAMPLER_WEIGHTS:
            return self.require(ref, kind=CheckpointKind.WEIGHTS)
        root = self.require(ref)
        if optimizer:
            raise CheckpointKindMismatch(f"{ref.uri} is a sampler_weights checkpoint, which loads weights only: "
                                         "load it with optimizer=false")
        if self.get(ref)["ephemeral"]:
            raise CheckpointKindMismatch(f"{ref.uri} is an ephemeral sampler save, which holds no weights to load")
        if not self.training_run(ref)["is_lora"]:
            raise CheckpointKindMismatch(f"{ref.uri} is a full fine-tune's sampler_weights checkpoint: "
                                         "only a LoRA one starts a run")
        return root

    def list(self, model_id: str, with_size: bool = True) -> List[Dict[str, Any]]:
        """Persistent records of a model, newest first, each with its uri and
        (optionally) the bytes under its root. Expired completed records are
        not listed."""
        out = []
        for rec in self.records(model_id):
            if rec["ephemeral"]:
                continue
            if rec["status"] == CheckpointStatus.COMPLETED.value and is_expired(rec):
                continue
            ref = CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
            item = dict(rec, uri=ref.uri)
            if with_size:
                item["size_bytes"] = self.size_bytes(ref)
            out.append(item)
        out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return out

    def size_bytes(self, ref: CheckpointRef) -> Optional[int]:
        """Bytes under the checkpoint's root; None when the root is gone."""
        root = self.root(ref)
        if not root.is_dir():
            return None
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs)

    def model_ids(self) -> List[str]:
        """Every model with a checkpoint record, live or not, or with only its counter:
        a model whose checkpoints are all gone is listed until it is released."""
        return sorted(d.name for d in self.metadata.checkpoints_dir.glob("*") if d.is_dir())

    def usage(self) -> Tuple[int, int]:
        """(count, bytes) over the completed persistent checkpoints of every
        model, including expired records until swept. A completed record
        whose root is gone counts with 0 bytes."""
        count = 0
        size_bytes = 0
        for model_id in self.model_ids():
            for rec in self.records(model_id):
                if rec["ephemeral"] or rec["status"] != CheckpointStatus.COMPLETED.value:
                    continue
                ref = CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
                count += 1
                size_bytes += self.size_bytes(ref) or 0
        return count, size_bytes

    # deletion ----------------------------------------------------------------

    def delete(self, ref: CheckpointRef) -> bool:
        """Remove the record and the bytes under the root. A backend's private
        artifacts under native/ are not touched (the store does not know them).

        A checkpoint still being saved is refused (CheckpointPending): the
        backend may be writing under the root, and `complete()` would turn a
        half-deleted record back into a completed one. The record goes only
        after the bytes.

        Any storage error on the way (the files, or the volume that holds the
        records) is raised as CheckpointDeleteFailed, so the client is told why
        and sweep_expired, which has no other handler, survives it. The message
        and the stored error carry the reason without the server's path; the
        full error is in the log. If the bytes could not be removed the record
        stays, marked failed so nothing loads a half-deleted checkpoint. The
        client can retry the delete, and so can the expiry sweep when the
        checkpoint has expired."""
        rec = self._before_change(ref)
        if rec is None:
            return False
        if rec["status"] == CheckpointStatus.PENDING.value:
            raise CheckpointPending(f"Checkpoint is still being created, so it cannot be deleted yet: {ref.uri}")
        root = self.root(ref)
        try:
            if root.is_dir():
                try:
                    shutil.rmtree(root)
                except OSError as e:
                    self._mark_delete_failed(ref, rec, e)
                    raise
            self.metadata.delete_checkpoint(ref.model_id, ref.record_key)
        except OSError as e:
            logger.error("Could not delete checkpoint %s (%s): %s", ref.uri, root, e)
            raise CheckpointDeleteFailed(f"Could not delete checkpoint {ref.uri}: {e.strerror or type(e).__name__}") from e
        logger.info("Deleted checkpoint %s (%s)", ref.uri, root)
        return True

    def _mark_delete_failed(self, ref: CheckpointRef, rec: Dict[str, Any], e: OSError) -> None:
        """Best effort: the volume that holds the records may be the thing that is failing, and then the caller's
        error is the one to report. `completed_at` stays: it is when the save finished."""
        rec.update(status=CheckpointStatus.FAILED.value, error=f"delete did not finish: {e.strerror or type(e).__name__}",
                   delete_failed=True)
        try:
            self._write(ref, rec)
        except OSError:
            logger.exception("Could not record the failed delete of %s", ref.uri)

    def release_model(self, model_id: str) -> int:
        """The model is gone from the server: drop its ephemeral records and
        its counter (it saves no more). Persistent checkpoints and native/ stay
        -- a client resumes from them after its training client is deleted."""
        n = 0
        for rec in self.records(model_id):
            if rec["ephemeral"]:
                ref = CheckpointRef.make(rec["model_id"], rec["kind"], rec["name"])
                self.metadata.delete_checkpoint(ref.model_id, ref.record_key)
                self._in_flight.discard(ref)
                n += 1
        self.metadata.delete_checkpoint(model_id, COUNTER_RECORD, missing_ok=True)
        return n
