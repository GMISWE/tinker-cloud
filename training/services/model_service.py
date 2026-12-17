"""
Model Service - Business Logic for Model Management

Handles:
- Model creation via TrainingBackend abstraction
- Model deletion (cleanup GPU resources)
- Model metadata retrieval

All model lifecycle operations delegate to the TrainingBackend instance.
"""
import asyncio
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

from ..backends.base import BackendHandle, TrainingBackend
from ..models.requests import OptimizerConfig
from ..checkpoints import CheckpointStore
from ..core import routing
from ..storage import MetadataStorage
from ..storage.metadata import MetadataReadError
from ..storage.sample_futures import SampleFutureStore
from ..utils.model_config import check_model_code, detect_architecture, detect_num_gpus, remote_code_trusted

if TYPE_CHECKING:
    from ..core.task_manager import TaskManager   # core.task_manager imports this package

logger = logging.getLogger(__name__)


class DeleteInProgress(Exception):
    """A delete of this model is already running; this one did not start."""


class CreateInProgress(Exception):
    """This model's create is still running; this delete did not start."""


class ModelService:
    """Service for managing ML model lifecycle and resources."""

    def __init__(self, backend: TrainingBackend, store: CheckpointStore, sample_futures: SampleFutureStore):
        self.backend = backend
        self.store = store
        self.sample_futures = sample_futures
        self._deleting: Set[str] = set()   # model ids whose backend delete is running
        # model id -> when this engine accepted its create (ISO 8601, UTC), while the create task is queued or
        # running (submit_create); the model's creation time is this, not the create's end
        self._creating: Dict[str, str] = {}

    def require_optimizer(self, optimizer_config: OptimizerConfig) -> None:
        """Raises ValueError (a 400) naming the backend when it does not serve
        the family; the router runs this before the create is queued."""
        if optimizer_config.type not in self.backend.SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"optimizer family {optimizer_config.type!r} is not served by {type(self.backend).__name__}; "
                f"{', '.join(sorted(self.backend.SUPPORTED_OPTIMIZERS))} are")

    def submit_create(
        self,
        task_manager: "TaskManager",
        *,
        request_id: str,
        operation: str,
        model_id: str,
        payload: Dict[str, Any],
        task_func: Callable[[], Awaitable[Dict[str, Any]]],
        seq_id: Optional[int] = None,
    ) -> str:
        """Queue the task that creates `model_id` and mark the model as creating until `task_func` ends:
        delete_model refuses it instead of answering "unknown", which the gateway reads as a confirmed
        delete. Returns the request id that owns the create.

        The mark goes on after the submit, so a submit that raises leaves none, and a resend that
        `create_task` answers with an earlier request adds none (that request's task owns its own).
        It still precedes the task's first step: this method does not await. The mark carries the time
        of this call, which create_model records as the model's creation time: a create can wait for
        GPUs and take minutes, and the time it was accepted is what the gateway compares."""
        accepted_at = datetime.now(timezone.utc).isoformat()

        async def creating() -> Dict[str, Any]:
            try:
                return await task_func()
            finally:
                del self._creating[model_id]

        owner = task_manager.create_task(
            request_id=request_id, operation=operation, model_id=model_id,
            payload=payload, task_func=creating, seq_id=seq_id,
        )
        if owner == request_id:
            self._creating[model_id] = accepted_at
        return owner

    async def create_model(
        self,
        model_id: str,
        request_id: str,
        base_model: str,
        lora_config: Optional[Dict[str, Any]],
        parallelism_config: Optional[Dict[str, Any]],
        metadata_storage: MetadataStorage,
        training_clients: Dict[str, Dict[str, Any]],
        training_runs_metadata: Dict[str, Dict[str, Any]],
        optimizer_config: OptimizerConfig,
        user_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create a new training model via the backend abstraction.

        `optimizer_config` passed `require_optimizer`; its record form is
        stored with the model. Runs inside the task `submit_create` queued for
        `model_id`: the model's creation time is that submit's.

        Returns:
            Dict with model_id, base_model, lora_config, status
        """
        logger.info("[%s] Creating model %s", request_id, model_id)

        # Whichever backend loads the model, its repository's code runs only for a model the operator trusts.
        await check_model_code(self.backend, base_model)

        # in a thread: its nvidia-smi fallback can wait out a 5 s timeout, and on the event loop
        # that wait would hold every request the engine is serving
        num_gpus = await asyncio.to_thread(detect_num_gpus) if self.backend.needs_gpus else 0
        if parallelism_config:
            num_gpus = parallelism_config.get("num_gpus", num_gpus)

        # The backend reads everything else from the model's own config.json
        # and its backend configuration. The URI is an identity; the backend
        # gets its own private area for this model, and weights arrive through
        # load_weights, never at create.
        native_root = self.store.native_root(model_id)

        handle = await self.backend.create_model(
            model_id=model_id,
            request_id=request_id,
            base_model=base_model,
            num_gpus=num_gpus,
            lora_config=lora_config,
            parallelism=parallelism_config,
            native_root=native_root,
            optimizer=optimizer_config.type,
        )
        # The backend holds this model's resources from here on, and the reaper and
        # delete_model find a handle only in training_clients: whatever raises below,
        # undo it once and report the original error.
        try:
            optimizer_record = optimizer_config.record()
            # validated before the save, so that a refused route leaves no record
            endpoint = routing.InferenceEndpoint(handle.inference_endpoints) if handle.inference_endpoints else None

            hf_path = handle.hf_path
            training_run_id = model_id
            metadata = {
                "training_run_id": model_id,
                "model_id": model_id,
                "base_model": base_model,
                "hf_path": hf_path,
                "lora_config": lora_config,
                "optimizer_config": optimizer_record,
                "objective": handle.objective,
                "num_labels": handle.num_labels,
                "created_at": datetime.now().isoformat(),
                "model_owner": "kgateway-user",
                "user_metadata": user_metadata,
                "is_lora": bool(lora_config and lora_config.get("rank", 0) > 0),
                "lora_rank": lora_config.get("rank", 0) if lora_config else 0,
                "corrupted": False,
                "last_request_time": datetime.now().isoformat(),
                "last_checkpoint": None,
                "last_sampler_checkpoint": None,
            }
            # whole or not at all, and the last step that can fail: a failed create leaves no record
            metadata_storage.save_training_run(model_id, metadata)
            training_runs_metadata[model_id] = metadata

            # Backend-agnostic record; engine state stays behind the handle.
            client_info = {
                "backend_handle": handle,
                "training_run_id": training_run_id,
                "hf_path": hf_path,
                "base_model": base_model,
                "lora_config": lora_config,
                "optimizer_config": optimizer_record,
                "has_training_requests": False,
                "created_at": self._creating[model_id],   # create_model runs only inside submit_create's task
            }
            training_clients[model_id] = client_info
            if endpoint is not None:
                routing.table.publish(model_id, endpoint)
        except Exception:
            await self._undo_failed_create(handle, request_id, model_id, training_clients, training_runs_metadata)
            raise

        logger.info("[%s] Model %s created successfully", request_id, model_id)
        return {
            "model_id": model_id,
            "base_model": base_model,
            "lora_config": lora_config,
            "status": "ready",
        }

    async def _undo_failed_create(
        self,
        handle: BackendHandle,
        request_id: str,
        model_id: str,
        training_clients: Dict[str, Dict[str, Any]],
        training_runs_metadata: Dict[str, Dict[str, Any]],
    ) -> None:
        """Take back what a create that is about to fail had registered, then free what the backend allocated.

        A step may not have run, so each tolerates its absence. If the backend
        cannot release the handle, no registry holds it any more: that leak is
        accepted and only the log shows it, because the create's own error is
        the one to report.
        """
        training_clients.pop(model_id, None)
        training_runs_metadata.pop(model_id, None)
        routing.table.withdraw(model_id)
        try:
            await self.backend.delete_model(handle)
        except Exception:
            logger.exception("[%s] Could not release %s after its create failed", request_id, model_id)

    def require_held(self, model_id: str, training_clients: Dict[str, Dict[str, Any]]) -> None:
        """Raises CreateInProgress while the model's create task runs, KeyError when this engine holds no such
        model: a delete or an unload is refused before it is queued."""
        if model_id in self._creating:
            raise CreateInProgress(f"Model {model_id}: a create is in progress")
        if model_id not in training_clients:
            raise KeyError(f"Model {model_id} not found")

    async def delete_model(
        self,
        model_id: str,
        training_clients: Dict[str, Dict[str, Any]],
        metadata_storage: MetadataStorage,
    ) -> Dict[str, Any]:
        """Delete training client and release GPU resources. One delete per model runs at a time:
        another that arrives while it runs raises DeleteInProgress and never reaches the backend,
        whose teardown would otherwise run twice (the model leaves `training_clients` only after it).
        A model whose create task is still running (a create via load: its load too) raises CreateInProgress."""
        self.require_held(model_id, training_clients)
        if model_id in self._deleting:
            raise DeleteInProgress(f"Model {model_id}: a delete is in progress")

        client_info = training_clients[model_id]
        self._deleting.add(model_id)
        try:
            await self.backend.delete_model(client_info["backend_handle"])
        finally:
            self._deleting.discard(model_id)

        # Registry first, route second: a sample resolves handle and route in
        # one synchronous stretch, so it sees "model gone", never a bare
        # "router not available"; a failed delete above leaves both intact.
        del training_clients[model_id]
        routing.table.withdraw(model_id)
        n = self.sample_futures.cancel_model(model_id)   # whatever was still in flight fails as "model deleted"
        if n:
            logger.info("Cancelled %d in-flight sample(s) of %s", n, model_id)
        # ephemeral sampler records and the save counter die with the model; persistent checkpoints
        # and the native area stay for a later resume
        try:
            self.store.release_model(model_id)
        except MetadataReadError:
            logger.exception("Failed to release checkpoints for %s during delete", model_id)

        if "training_run_id" in client_info:
            metadata_storage.update_training_run(
                client_info["training_run_id"],
                {"last_request_time": datetime.now().isoformat()},
            )

        logger.info("Deleted model %s", model_id)
        return {
            "model_id": model_id,
            "message": "Training client resources freed, metadata preserved for resume",
            "resources_freed": ["backend_resources"],
        }

    def get_model_info(
        self,
        model_id: str,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Get model info for tokenizer initialization."""
        if model_id not in training_clients:
            raise KeyError(f"Model {model_id} not found")

        client_info = training_clients[model_id]

        # Backend-agnostic: the LoRA shape and model name are what the client
        # asked for at create time (the engine's local checkpoint path is not
        # the client's business).
        lora_rank = int((client_info.get("lora_config") or {}).get("rank") or 0)
        is_lora = lora_rank > 0
        model_name = client_info["base_model"]
        arch = detect_architecture(model_name)

        return {
            "model_id": model_id,
            "model_data": {"arch": arch, "model_name": model_name},
            "is_lora": is_lora,
            "lora_rank": lora_rank if is_lora else None,
            "model_name": model_name,
            "optimizer_config": client_info["optimizer_config"],
        }

    def get_tokenizer_info(
        self,
        model_id: str,
        training_clients: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Get tokenizer information from HuggingFace model."""
        if model_id not in training_clients:
            raise KeyError(f"Model {model_id} not found")

        client_info = training_clients[model_id]
        hf_path = client_info.get("hf_path")

        if not hf_path:
            raise ValueError("HuggingFace path not available")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(hf_path, trust_remote_code=remote_code_trusted(hf_path))

        return {
            "vocab_size": len(tokenizer),
            "model_max_length": tokenizer.model_max_length,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "bos_token_id": tokenizer.bos_token_id,
            "special_tokens": {
                "pad_token": tokenizer.pad_token,
                "eos_token": tokenizer.eos_token,
                "bos_token": tokenizer.bos_token,
                "unk_token": tokenizer.unk_token,
            },
            "hf_checkpoint": hf_path,
        }

    def list_training_runs(
        self, limit: int, offset: int, metadata_storage: MetadataStorage,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """One page of every recorded run, live or deleted, newest first by creation (so
        offsets stay stable while runs train), and the total."""
        runs = metadata_storage.list_training_runs(limit=None)
        runs.sort(key=lambda m: (m["created_at"], m["training_run_id"]), reverse=True)
        return runs[offset:offset + limit], len(runs)

    def get_training_run_metadata(
        self,
        model_id: str,
        metadata_storage: MetadataStorage,
    ) -> Dict[str, Any]:
        """Load persistent training run metadata."""
        metadata = metadata_storage.load_training_run(model_id)
        if not metadata:
            raise KeyError(f"Training run {model_id} not found")

        metadata_storage.update_training_run(
            model_id,
            {"last_request_time": datetime.now().isoformat()},
        )
        return metadata
