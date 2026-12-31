"""The durable records as the gateway answers for them: every engine's training runs and checkpoints, from the state
server, whether or not an engine is up. Nothing here writes."""
import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..checkpoints.kinds import CheckpointKind, CheckpointStatus
from ..checkpoints.store import CheckpointReader, CheckpointRef
from ..config import StorageConfig
from ..models.requests import CheckpointSearchCursor, CheckpointSearchRequest, owner_is_local, require_known_projects
from ..models.responses import (
    CHECKPOINT_TYPES,
    Checkpoint,
    CheckpointSearchResponse,
    CheckpointsListResponse,
    TrainingRunResponse,
    WeightsInfoResponse,
    str_metadata,
)
from ..state import json_records
from ..state.records import Records, in_batches


logger = logging.getLogger(__name__)


class RunNotFound(LookupError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"Training run {run_id} not found")


class RecordsNotTakenOver(Exception):
    """Records of an earlier release still wait in files; an answer without them would miss them."""


def _created_at(rec: Dict[str, Any]) -> datetime:
    """Aware UTC: records hold naive UTC, and the SDK CLI compares it with aware dates."""
    return datetime.fromisoformat(rec["created_at"]).replace(tzinfo=timezone.utc)


def _checkpoint(rec: Dict[str, Any], run: Optional[Dict[str, Any]]) -> Checkpoint:
    """A listed record as the SDK's Checkpoint. `run` is its run's record; None for a checkpoint older than those."""
    kind = CheckpointKind(rec["kind"])
    return Checkpoint(
        checkpoint_id=f"{kind.value}/{rec['name']}", checkpoint_type=CHECKPOINT_TYPES[kind],
        time=_created_at(rec).isoformat(), tinker_path=rec["uri"], size_bytes=rec["size_bytes"], status=rec["status"],
        expires_at=rec.get("expires_at"),  # absent on records older than ttl support
        user_metadata=rec.get("user_metadata"),  # absent on records older than user_metadata support
        base_model=None if run is None else run["base_model"],
    )


@dataclass(frozen=True)
class Keeper:
    """The engine that writes a run's checkpoints now: the one its id names, or the one that took them over."""
    engine: str
    base_model: Optional[str]   # None: checkpoints older than the run records


class DurableRecords:
    def __init__(self, storage: StorageConfig) -> None:
        self._storage = storage
        self._records = Records(storage.state_url)
        self._checkpoints = CheckpointReader(storage.checkpoint_base, self._records)

    async def _ready(self) -> None:
        waiting = await json_records.waiting(self._records, self._storage)
        if waiting:
            logger.warning("Records of an earlier release wait for an engine's start to take them over: %s",
                           ", ".join(map(str, waiting)))
            raise RecordsNotTakenOver("the records of an earlier release are not taken over yet; retry")

    async def _run(self, run_id: str) -> Dict[str, Any]:
        run = await self._records.run(run_id)
        if run is None:
            raise RunNotFound(run_id)
        return run

    async def keeper(self, run_id: str) -> Optional[Keeper]:
        """None when the run has no checkpoints (left)."""
        writer, run = await asyncio.gather(self._records.writer(run_id), self._records.run(run_id))
        if writer is None:
            await self._ready()   # one that waits in an earlier release's files is there
            writer, run = await asyncio.gather(self._records.writer(run_id), self._records.run(run_id))   # or came since
        if writer is None:
            return None
        return Keeper(writer, None if run is None else run["base_model"])

    async def _runs_of(self, recs: Sequence[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
        return await in_batches(sorted({rec["model_id"] for rec in recs}), self._records.run)

    async def _shown_run(self, run: Dict[str, Any]) -> TrainingRunResponse:
        """A stored run as the SDK's TrainingRun. Its last checkpoints are the newest loadable ones of the two kinds
        it names."""
        latest: Dict[str, Optional[Checkpoint]] = {"last_checkpoint": None, "last_sampler_checkpoint": None}
        field_of = {CheckpointKind.WEIGHTS: "last_checkpoint", CheckpointKind.SAMPLER_WEIGHTS: "last_sampler_checkpoint"}
        for rec in await self._checkpoints.list(run["training_run_id"]):   # newest first
            field = field_of.get(CheckpointKind(rec["kind"]))   # None: a run names no external checkpoint
            if field is not None and latest[field] is None and rec["status"] == CheckpointStatus.COMPLETED.value:
                latest[field] = _checkpoint(rec, run)
        shown = {**run, **latest}
        if shown["lora_rank"] == 0:   # stored full-parameter rank, null on the SDK's TrainingRun
            shown["lora_rank"] = None
        if shown.get("user_metadata") is not None:   # absent on older runs
            shown["user_metadata"] = str_metadata(shown["user_metadata"])
        return TrainingRunResponse(**shown)

    async def training_run(self, run_id: str) -> TrainingRunResponse:
        await self._ready()
        return await self._shown_run(await self._run(run_id))

    async def training_runs(self, limit: int, offset: int) -> Tuple[List[TrainingRunResponse], int]:
        """One page of every recorded run, live or deleted, newest first by creation (so offsets stay stable while
        runs train), and the total."""
        await self._ready()
        runs, total = await self._records.page_of_runs(limit, offset)
        return [await self._shown_run(run) for run in runs], total

    async def checkpoints_of(self, run_id: str) -> bytes:
        """The JSON of a CheckpointsListResponse, made in a thread: this list has no pages."""
        await self._ready()
        run = await self._run(run_id)
        recs = await self._checkpoints.list(run_id)

        def answer() -> bytes:
            listed = CheckpointsListResponse(checkpoints=[_checkpoint(rec, run) for rec in recs], cursor=None)
            return listed.model_dump_json().encode()
        return await asyncio.to_thread(answer)

    async def checkpoints(self, limit: int, offset: int) -> Tuple[List[Checkpoint], int]:
        """One page of every run's checkpoints, newest first, and the total."""
        await self._ready()
        recs = await self._checkpoints.list_all()
        page = recs[offset:offset + limit]
        runs = await self._runs_of(page)
        return [_checkpoint(rec, runs[rec["model_id"]]) for rec in page], len(recs)

    async def search(self, request: CheckpointSearchRequest) -> CheckpointSearchResponse:
        """Filter before paging. A UUID made of the URI breaks ties of time. Owner and project as in session search."""
        require_known_projects(request.project_ids or [])
        if request.project_ids == [] or not owner_is_local(request.owner):   # [] names no project: it matches nothing
            return CheckpointSearchResponse(checkpoints=[])
        await self._ready()
        recs = await self._checkpoints.list_all()
        runs = await self._runs_of(recs)

        def matches(rec: Dict[str, Any]) -> bool:
            run = runs[rec["model_id"]]
            metadata = rec.get("user_metadata") or {}   # old records may carry none
            return ((request.base_models is None or (run is not None and run["base_model"] in request.base_models))
                    and request.checkpoint_type in (None, CHECKPOINT_TYPES[CheckpointKind(rec["kind"])])
                    and all(k in metadata and metadata[k] == v for k, v in request.user_metadata.items()))

        def place(rec: Dict[str, Any]) -> Tuple[datetime, str]:
            return _created_at(rec), str(uuid.uuid5(uuid.NAMESPACE_URL, rec["uri"]))

        def pick() -> List[Tuple[Tuple[datetime, str], Dict[str, Any]]]:
            placed = [(place(rec), rec) for rec in recs if matches(rec)]
            if request.cursor is not None:
                after = (request.cursor.last_created_at, request.cursor.last_checkpoint_uuid)
                placed = [p for p in placed if p[0] < after]
            return sorted(placed, key=lambda p: p[0], reverse=True)
        found = await asyncio.to_thread(pick)
        page, cursor = found[:request.limit], None
        if len(found) > request.limit:
            cursor = CheckpointSearchCursor(last_created_at=page[-1][0][0], last_checkpoint_uuid=page[-1][0][1])
        return CheckpointSearchResponse(checkpoints=[_checkpoint(rec, runs[rec["model_id"]]) for _, rec in page],
                                        next_cursor=cursor)

    async def checkpoint_count(self, run_ids: List[str]) -> int:
        """The listed checkpoints of these runs; a run with no record (its create never finished) has none."""
        await self._ready()
        return sum([len(await self._checkpoints.list(run_id)) for run_id in run_ids])

    async def usage(self) -> Tuple[int, int]:
        await self._ready()
        return await self._checkpoints.usage()

    async def weights_info(self, uri: str) -> WeightsInfoResponse:
        """The model behind a completed checkpoint, from its run's record: a create writes it, and nothing changes the
        base model or the LoRA shape after that."""
        ref = CheckpointRef.parse(uri)
        await self._ready()
        rec = await self._checkpoints.require(ref)
        run = await self._run(ref.model_id)
        flags = {flag: run["lora_config"][flag] if run["is_lora"] else None
                 for flag in ("train_unembed", "train_mlp", "train_attn")}
        return WeightsInfoResponse(base_model=run["base_model"], is_lora=run["is_lora"],
                                   lora_rank=run["lora_rank"] if run["is_lora"] else None, **flags,
                                   optimizer_config=self._checkpoints.optimizer_config(rec))

    async def external_files(self, run_id: str, name: str) -> Dict[str, Path]:
        """The files of a completed external_weights checkpoint, by relative path."""
        ref = CheckpointRef.make(run_id, CheckpointKind.EXTERNAL_WEIGHTS, name)
        await self._ready()
        return await self._checkpoints.files(ref)
