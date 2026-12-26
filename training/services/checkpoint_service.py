"""
Checkpoint Service - saves and loads.

The service orchestrates: the store (training/checkpoints) decides where a
checkpoint lives and records what happened to it; the backend writes and
reads directories it is handed. A save commits only when the store records
completion.
"""
import logging
import time
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from tinkercloud_state_client import StateRefused, StateUnavailable

from ..backends.base import TrainingBackend
from ..core.model_state import ModelNotFound
from ..checkpoints.kinds import CheckpointKind
from ..checkpoints.store import CheckpointRef, CheckpointSaveOptions, CheckpointStore
from ..checkpoints.store import Record
from ..models.requests import OptimizerConfig

logger = logging.getLogger(__name__)

def _server_chosen_name(prefix: str) -> str:
    """The name of a save that names none. It is unique: two such saves in one second are two checkpoints."""
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:8]}"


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
        """Write the save and complete it, or fail it. Returns the bytes it wrote."""
        try:
            if ticket.ref.kind is CheckpointKind.EXTERNAL_WEIGHTS:
                await self.backend.export_external_weights(handle, ticket.root, ticket.step)
            else:
                await self.backend.save_checkpoint(
                    handle, ticket.root, step=ticket.step, persist=ticket.step is not None,
                )
            return (await self.store.complete(ticket))["size_bytes"]
        except BaseException as e:
            await self.store.try_fail(ticket, str(e) or type(e).__name__)
            raise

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
        ticket = await self.store.begin_save(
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
        ticket = await self.store.begin_save(
            model_id, CheckpointKind.EXTERNAL_WEIGHTS, name,
            options=options, weight_version=handle.weight_version,
            optimizer_config=client_info["optimizer_config"],
        )
        logger.info("[%s] Exporting external weights for %s to %s (step %s)", request_id, model_id, ticket.ref.uri, ticket.step)
        size_bytes = await self._save(handle, ticket)
        logger.info("[%s] External weights exported: %s (%d bytes)", request_id, ticket.ref.uri, size_bytes)
        return {"path": ticket.ref.uri, "size_bytes": size_bytes, "type": "save_weights_external"}

    def require_load_family(self, client_info: Dict[str, Any], ref: CheckpointRef, saved_record: Record, optimizer: bool,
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
            saved = self.store.optimizer_config(saved_record)["type"]
            if saved != family:
                raise ValueError(f"checkpoint {ref.uri} holds {saved} optimizer state but the model's optimizer is {family}; "
                                 "load it with optimizer=false")

    async def load_weights(
        self,
        model_id: str,
        request_id: str,
        ref: CheckpointRef,
        training_clients: Dict[str, Dict[str, Any]],
        optimizer: bool = False,
    ) -> Dict[str, Any]:
        """Load a completed checkpoint into a live model: weights, plus
        optimizer state when asked (the backend refuses rather than partially
        resumes). Which checkpoints a load may read: CheckpointStore.resolve_resume."""
        handle = self._client(training_clients, model_id)["backend_handle"]
        root = self.store.root(await self.store.resolve_resume(ref, optimizer))
        logger.info("[%s] Loading %s for %s from %s", request_id,
                    "weights + optimizer state" if optimizer else "weights", model_id, ref.uri)
        await self.backend.load_checkpoint(handle, root, optimizer=optimizer)
        try:
            await self.store.record_store.update_run(
                model_id, {"loaded_from": ref.uri, "last_request_time": datetime.utcnow().isoformat()},
            )
        except (StateUnavailable, StateRefused):   # the model holds the weights whatever its record says: the load is done
            logger.exception("[%s] Loaded %s into %s, but the run's record does not say so", request_id, ref.uri, model_id)
        return {"type": "load_weights", "path": ref.uri, "model_id": model_id}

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
        ticket = await self.store.begin_save(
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
        ticket = await self.store.begin_save(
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
