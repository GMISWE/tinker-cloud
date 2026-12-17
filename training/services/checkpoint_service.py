"""
Checkpoint Service - saves, loads, listing and deletion.

The service orchestrates: the store (training/checkpoints) decides where a
checkpoint lives and records what happened to it; the backend writes and
reads directories it is handed. A save commits only when the store records
completion. An interrupted save restores the old checkpoint or fails a new name.
"""
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple

from ..backends.base import TrainingBackend
from ..core.model_state import ModelNotFound
from ..checkpoints import CheckpointKind, CheckpointRef, CheckpointSaveOptions, CheckpointStatus, CheckpointStore, is_expired
from ..models.requests import CheckpointSearchCursor, CheckpointSearchRequest, OptimizerConfig, owner_is_local, require_known_projects
from ..models.responses import Checkpoint, CheckpointSearchResponse, CheckpointType
from ..storage import MetadataStorage

logger = logging.getLogger(__name__)

# store kind -> the SDK's CheckpointType
CHECKPOINT_TYPES: Dict[CheckpointKind, CheckpointType] = {
    CheckpointKind.WEIGHTS: "training",
    CheckpointKind.SAMPLER_WEIGHTS: "sampler",
    CheckpointKind.EXTERNAL_WEIGHTS: "external",
}


def _server_chosen_name(prefix: str) -> str:
    """The name of a save that names none. It is unique: two such saves in one second are two checkpoints."""
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}"


def _created_at(record: Dict[str, Any]) -> datetime:
    """The record's creation time as an aware UTC instant (MetadataStorage writes naive UTC)."""
    return datetime.fromisoformat(record["created_at"]).replace(tzinfo=timezone.utc)


class CheckpointService:
    """Service for managing model checkpoints and weights."""

    def __init__(self, backend: TrainingBackend, store: CheckpointStore):
        self.backend = backend
        self.store = store

    @staticmethod
    def _client(training_clients: Dict[str, Dict[str, Any]], model_id: str) -> Dict[str, Any]:
        if model_id not in training_clients:
            raise ModelNotFound(model_id)
        return training_clients[model_id]

    async def _save(self, handle, ticket) -> Optional[int]:
        """Write the save and complete it, or roll it back. An external export returns the bytes it wrote."""
        size_bytes = None
        try:
            if ticket.ref.kind is CheckpointKind.EXTERNAL_WEIGHTS:
                await self.backend.export_external_weights(handle, ticket.root, ticket.step)
                # A successful export can reach its TTL while the backend is writing.
                # Count the bytes written, without applying the download visibility check.
                size_bytes = self.store.size_bytes(ticket.ref)
                if size_bytes is None:
                    raise FileNotFoundError(f"Export directory is missing for {ticket.ref.uri}")
            else:
                await self.backend.save_checkpoint(
                    handle, ticket.root, step=ticket.step, persist=ticket.step is not None,
                )
            self.store.complete(ticket.ref)
        except BaseException as e:
            self.store.try_fail(ticket.ref, str(e) or type(e).__name__)
            raise
        return size_bytes

    async def save_weights(
        self,
        model_id: str,
        request_id: str,
        path: Optional[str],
        options: CheckpointSaveOptions,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Save a training checkpoint (weights + whatever optimizer state the
        backend can write) under the name the client chose."""
        client_info = self._client(training_clients, model_id)
        handle = client_info["backend_handle"]
        name = path or _server_chosen_name("checkpoint")
        ticket = self.store.begin_save(
            model_id, CheckpointKind.WEIGHTS, name,
            options=options, weight_version=handle.weight_version,
            optimizer_config=client_info["optimizer_config"],
        )
        logger.info("[%s] Saving weights for %s to %s (step %s)", request_id, model_id, ticket.ref.uri, ticket.step)
        await self._save(handle, ticket)
        logger.info("[%s] Weights saved: %s", request_id, ticket.ref.uri)
        return {"path": ticket.ref.uri, "step": ticket.step, "name": name, "type": "save_weights"}

    async def save_weights_external(
        self,
        model_id: str,
        request_id: str,
        name: str,
        options: CheckpointSaveOptions,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Export the weights in HF format under an external_weights checkpoint;
        the files are then served one by one through signed URLs."""
        client_info = self._client(training_clients, model_id)
        handle = client_info["backend_handle"]
        ticket = self.store.begin_save(
            model_id, CheckpointKind.EXTERNAL_WEIGHTS, name,
            options=options, weight_version=handle.weight_version,
            optimizer_config=client_info["optimizer_config"],
        )
        logger.info("[%s] Exporting external weights for %s to %s (step %s)", request_id, model_id, ticket.ref.uri, ticket.step)
        size_bytes = await self._save(handle, ticket)
        logger.info("[%s] External weights exported: %s (%d bytes)", request_id, ticket.ref.uri, size_bytes)
        return {"path": ticket.ref.uri, "size_bytes": size_bytes, "type": "save_weights_external"}

    def require_load_family(self, client_info: Dict[str, Any], ref: CheckpointRef, optimizer: bool,
                            optimizer_config: Optional[OptimizerConfig]) -> None:
        """Raises ValueError (a 400) naming both families when a load would
        mix them: a declared `optimizer_config` that
        is not the model's, or optimizer state from a checkpoint of another
        family. A weights-only load crosses families freely."""
        family = client_info["optimizer_config"]["type"]
        if optimizer_config is not None and optimizer_config.type not in self.backend.SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"optimizer family {optimizer_config.type!r} is not served by {type(self.backend).__name__}; "
                f"{', '.join(sorted(self.backend.SUPPORTED_OPTIMIZERS))} are")
        if optimizer_config is not None and optimizer_config.type != family:
            raise ValueError(f"load_weights declares optimizer {optimizer_config.type} but the model's optimizer is {family}")
        if optimizer:
            saved = self.store.optimizer_config(ref)["type"]
            if saved != family:
                raise ValueError(f"checkpoint {ref.uri} holds {saved} optimizer state but the model's optimizer is {family}; "
                                 "load it with optimizer=false")

    async def load_weights(
        self,
        model_id: str,
        request_id: str,
        ref: CheckpointRef,
        training_clients: Dict[str, Dict[str, Any]],
        metadata_storage: MetadataStorage,
        optimizer: bool = False,
    ) -> Dict[str, Any]:
        """Load a completed checkpoint into a live model: weights, plus
        optimizer state when asked (the backend refuses rather than partially
        resumes). Which checkpoints a load may read: CheckpointStore.resolve_resume."""
        handle = self._client(training_clients, model_id)["backend_handle"]
        root = self.store.resolve_resume(ref, optimizer)
        logger.info("[%s] Loading %s for %s from %s", request_id,
                    "weights + optimizer state" if optimizer else "weights", model_id, ref.uri)
        await self.backend.load_checkpoint(handle, root, optimizer=optimizer)
        metadata_storage.update_training_run(
            model_id, {"loaded_from": ref.uri, "last_request_time": datetime.now().isoformat()},
        )
        return {"type": "load_weights", "path": ref.uri, "model_id": model_id}

    def _checkpoint(self, rec: Dict[str, Any], base_model: Optional[str]) -> Checkpoint:
        """A store record (from store.list) as the SDK's Checkpoint, its size walked now. `base_model` is its
        run's, read once per run by the caller."""
        kind = CheckpointKind(rec["kind"])
        return Checkpoint(
            checkpoint_id=f"{kind.value}/{rec['name']}",
            checkpoint_type=CHECKPOINT_TYPES[kind],
            # created_at is naive UTC (MetadataStorage.save_checkpoint); the SDK CLI compares it with aware dates
            time=_created_at(rec).isoformat(),
            tinker_path=rec["uri"],
            size_bytes=self.store.size_bytes(CheckpointRef.parse(rec["uri"])),
            status=rec["status"],
            expires_at=rec.get("expires_at"),  # absent on records older than ttl support
            user_metadata=rec.get("user_metadata"),  # absent on records older than user_metadata support
            base_model=base_model,
        )

    def _base_model(self, model_id: str) -> Optional[str]:
        """The stored base model. None for a legacy checkpoint without a training-run record."""
        run = self.store.metadata.load_training_run(model_id)
        return run["base_model"] if run is not None else None

    def list_checkpoints(self, model_id: str) -> List[Checkpoint]:
        """A training run's checkpoints, newest first."""
        base_model = self._base_model(model_id)
        return [self._checkpoint(rec, base_model) for rec in self.store.list(model_id, with_size=False)]

    def list_all_checkpoints(self, limit: int, offset: int) -> Tuple[List[Checkpoint], int]:
        """One page of every training run's checkpoints, newest first, and the
        total. Sizes are walked for the page only, not for every checkpoint."""
        records = [rec for model_id in self.store.model_ids() for rec in self.store.list(model_id, with_size=False)]
        records.sort(key=lambda r: (r["created_at"], r["uri"]), reverse=True)
        page = records[offset:offset + limit]
        base_models = {model_id: self._base_model(model_id) for model_id in {rec["model_id"] for rec in page}}
        return [self._checkpoint(rec, base_models[rec["model_id"]]) for rec in page], len(records)

    def search_checkpoints(self, request: CheckpointSearchRequest) -> CheckpointSearchResponse:
        """Filter persistent records before paging. A stable URI-derived UUID breaks time ties;
        file sizes are walked only for the selected page. Owner/project rules match session search."""
        require_known_projects(request.project_ids or [])
        if request.project_ids == [] or not owner_is_local(request.owner):   # [] names no project: it matches nothing
            return CheckpointSearchResponse(checkpoints=[])

        matches = []
        run_base_model: Dict[str, Optional[str]] = {}   # each run's record is read once, and only when a filter or a match needs it

        def base_model_of(model_id: str) -> Optional[str]:
            if model_id not in run_base_model:
                run_base_model[model_id] = self._base_model(model_id)
            return run_base_model[model_id]

        for model_id in self.store.model_ids():
            if request.base_models is not None and base_model_of(model_id) not in request.base_models:
                continue
            for record in self.store.list(model_id, with_size=False):
                if request.checkpoint_type is not None and CHECKPOINT_TYPES[CheckpointKind(record["kind"])] != request.checkpoint_type:
                    continue
                metadata = record.get("user_metadata") or {}  # old records may carry no metadata
                if not all(k in metadata and metadata[k] == v for k, v in request.user_metadata.items()):
                    continue
                created = _created_at(record)
                checkpoint_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, record["uri"]))
                if request.cursor is not None and (created, checkpoint_uuid) >= (
                    request.cursor.last_created_at, request.cursor.last_checkpoint_uuid
                ):
                    continue
                matches.append((created, checkpoint_uuid, record))
        matches.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        page = matches[:request.limit]
        cursor = None
        if len(matches) > request.limit:
            created, checkpoint_uuid, _ = page[-1]
            cursor = CheckpointSearchCursor(last_created_at=created, last_checkpoint_uuid=checkpoint_uuid)
        return CheckpointSearchResponse(
            checkpoints=[self._checkpoint(entry[2], base_model_of(entry[2]["model_id"])) for entry in page], next_cursor=cursor)

    def latest_checkpoints(self, model_id: str) -> Dict[str, Optional[Checkpoint]]:
        """A run's newest loadable checkpoint of each kind a TrainingRun names:
        completed and not expired when selected."""
        base_model = self._base_model(model_id)
        latest: Dict[str, Optional[Checkpoint]] = {"last_checkpoint": None, "last_sampler_checkpoint": None}
        field_of = {CheckpointKind.WEIGHTS: "last_checkpoint", CheckpointKind.SAMPLER_WEIGHTS: "last_sampler_checkpoint"}
        for rec in self.store.list(model_id, with_size=False):   # newest first
            field = field_of.get(CheckpointKind(rec["kind"]))   # None: a run names no external checkpoint
            if field is None or latest[field] is not None:
                continue
            # Another checkpoint's size walk can outlast this one's TTL.
            if rec["status"] != CheckpointStatus.COMPLETED.value or is_expired(rec):
                continue
            latest[field] = self._checkpoint(rec, base_model)
        return latest

    async def save_ephemeral_sampler(
        self,
        model_id: str,
        request_id: str,
        sampling_session_seq_id: int,
        options: CheckpointSaveOptions,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Record a sampler that names no checkpoint. Its weights already reached the
        inference engine, so the backend writes nothing and the record only names the
        sampler; the client gets path=None and a sampling_session_id, the two fields of the SDK's
        `SaveWeightsForSamplerResponseInternal` (`types/save_weights_for_sampler_response.py`)."""
        client_info = self._client(training_clients, model_id)
        handle = client_info["backend_handle"]
        name = f"{model_id}_{sampling_session_seq_id}_{uuid.uuid4().hex[:8]}"
        ticket = self.store.begin_save(
            model_id, CheckpointKind.SAMPLER_WEIGHTS, name, persist=False, weight_version=handle.weight_version,
            options=options,
            optimizer_config=client_info["optimizer_config"],
        )
        logger.info("[%s] Ephemeral sampler save for %s: %s", request_id, model_id, ticket.ref.uri)
        await self._save(handle, ticket)
        return {
            "path": None, "sampling_session_id": name, "uri": ticket.ref.uri,
            "type": "save_weights_for_sampler",
        }

    async def save_weights_for_sampler(
        self,
        model_id: str,
        request_id: str,
        name: Optional[str],
        options: CheckpointSaveOptions,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Save sampler weights as a checkpoint, under `name` or a name the server chooses."""
        client_info = self._client(training_clients, model_id)
        handle = client_info["backend_handle"]
        name = name or _server_chosen_name("sampler")
        ticket = self.store.begin_save(
            model_id, CheckpointKind.SAMPLER_WEIGHTS, name, weight_version=handle.weight_version,
            options=options,
            optimizer_config=client_info["optimizer_config"],
        )
        logger.info("[%s] Saving sampler weights for %s to %s (step %s)", request_id, model_id, ticket.ref.uri, ticket.step)
        await self._save(handle, ticket)
        logger.info("[%s] Sampler weights saved: %s", request_id, ticket.ref.uri)
        return {
            "path": ticket.ref.uri, "sampling_session_id": None, "uri": ticket.ref.uri,
            "step": ticket.step, "name": name, "type": "save_weights_for_sampler",
        }
