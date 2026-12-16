"""
Models Router - HTTP Layer for Model Management

Endpoints:
- POST /api/v1/create_model - Create training model with Ray actors
- POST /api/v1/delete_model - Delete model and free GPU resources
- POST /api/v1/unload_model - Unload model (Tinker SDK compatible alias for delete_model)
- POST /api/v1/get_info - Get model metadata for tokenizer
- GET /api/v1/get_tokenizer - Get tokenizer information
- GET /api/v1/training_runs - List training runs (paginated)
- GET /api/v1/training_runs/{model_id} - Get training run metadata
"""
import logging
from typing import Dict, Literal, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from ..storage.futures import DuplicateSeqId
from ..services.checkpoint_service import CheckpointService
from ..services.model_service import CreateInProgress, DeleteInProgress, ModelService
from ..core.task_manager import TaskManager
from ..core.dependencies import (
    verify_api_key_dep,
    get_checkpoint_service,
    get_model_service, 
    known_project,
    get_metadata_storage,
    get_task_manager,
    get_training_clients,
    get_training_runs_metadata, 
)
from ..storage import MetadataStorage
from ..models.requests import (
    MAX_PAGE_LIMIT,
    CreateModelRequest,
    DeleteModelRequest,
    UnloadModelRequest,
    GetInfoRequest,
)
from ..models.responses import (
    AsyncOperationResponse,
    DeleteModelResponse,
    UnloadModelResponse,
    GetInfoResponse,
    ModelData,
    Cursor,
    TrainingRunResponse,
    TrainingRunsResponse,
    TokenizerInfo,
    SpecialTokens,
    str_metadata,
)
from ..utils import generate_request_id
from ..utils.helpers import MODEL_ID_HEADER, engine_name, engine_name_of

logger = logging.getLogger(__name__)

router = APIRouter()


# ============================================================================
# Model Management Endpoints
# ============================================================================

@router.post("/api/v1/create_model", response_model=AsyncOperationResponse)
async def create_model(
    request: CreateModelRequest,
    http_request: Request,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    task_manager: TaskManager = Depends(get_task_manager),
    metadata_storage: MetadataStorage = Depends(get_metadata_storage),
    training_clients: Dict = Depends(get_training_clients),
    training_runs_metadata: Dict = Depends(get_training_runs_metadata),
    x_model_id: Optional[str] = Header(None, alias=MODEL_ID_HEADER),
):
    """
    Create a new training model with Ray actors and GPU resources.
    This operation is asynchronous - use retrieve_future to check status.

    The gateway records the model before the request reaches here. Resends carry its
    model id and get the original request's future.
    """
    if not x_model_id:
        raise HTTPException(status_code=400, detail=f"{MODEL_ID_HEADER} is required: model ids are minted by the gateway")
    if engine_name_of(x_model_id) != engine_name():
        raise HTTPException(status_code=400, detail=f"{MODEL_ID_HEADER} {x_model_id!r} does not name this engine ({engine_name()})")
    model_id = x_model_id
    payload = request.model_dump()
    futures_storage = task_manager.futures_storage
    try:
        first = futures_storage.filed_create(model_id, payload)
    except DuplicateSeqId as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    if first is not None:
        if first.create_failed:
            # The resend may have recorded the failed model at the gateway again.
            await report_create_failed(http_request, model_id)
            return AsyncOperationResponse(request_id=first.request_id, model_id=model_id)
        if first.status == "pending":
            return AsyncOperationResponse(request_id=first.request_id, model_id=model_id)
    if model_id in training_clients:
        if futures_storage.has_pending_unload(model_id):
            raise HTTPException(status_code=409, detail=f"Model {model_id} is being unloaded")
        if first is not None:
            return AsyncOperationResponse(request_id=first.request_id, model_id=model_id)
        raise HTTPException(status_code=400, detail=f"Model {model_id} already exists but its create future expired")
    if first is not None or metadata_storage.load_training_run(model_id) is not None:
        raise HTTPException(status_code=400, detail=f"Model {model_id} was deleted, or freed by an engine restart")

    # The family is fixed for the model's life; a family the
    # backend does not serve fails here, not by training under another one.
    try:
        request.optimizer_config.check()
        service.require_optimizer(request.optimizer_config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    request_id = generate_request_id()

    async def execute():
        try:
            return await service.create_model(
                model_id=model_id,
                request_id=request_id,
                base_model=request.base_model,
                lora_config=request.lora_config.dict() if request.lora_config else None,
                # Only a supplied num_gpus overrides the count in ModelService and the Miles builder.
                parallelism_config=(request.parallelism_config.model_dump(exclude_none=True)
                                    if request.parallelism_config else None),
                metadata_storage=metadata_storage,
                training_clients=training_clients,
                training_runs_metadata=training_runs_metadata,
                optimizer_config=request.optimizer_config,
                user_metadata=request.user_metadata,
            )
        except Exception:
            # A resend can arrive while the report is still on its way.
            futures_storage.mark_create_failed(request_id)
            await report_create_failed(http_request, model_id)
            raise

    # Do not await between looking up the first future and filing a new one.
    service.submit_create(
        task_manager,
        request_id=request_id,
        operation="create_model",
        model_id=model_id,
        payload=payload,
        task_func=execute,
    )

    return AsyncOperationResponse(
        request_id=request_id,
        model_id=model_id
    )


async def report_create_failed(http_request: Request, model_id: str) -> None:
    """Tell the gateway, which recorded `model_id` at submit, that no such model is coming: its row
    goes now, not at the next delete. A gateway that does not answer is logged beside the create's
    own error, which is the one the request reports."""
    gateway = http_request.app.state.gateway_client
    if gateway is not None:   # None: an engine with no gateway
        try:
            await gateway.model_failed(model_id)
        except httpx.HTTPError:
            logger.exception("Gateway did not drop the failed model %s", model_id)


@router.post("/api/v1/delete_model", response_model=DeleteModelResponse)
async def delete_model(
    request: DeleteModelRequest,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    metadata_storage: MetadataStorage = Depends(get_metadata_storage),
    training_clients: Dict = Depends(get_training_clients),
):
    """Delete training client and release GPU resources."""
    try:
        result = await service.delete_model(
            model_id=request.model_id,
            training_clients=training_clients,
            metadata_storage=metadata_storage
        )
        return DeleteModelResponse(**result)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except (CreateInProgress, DeleteInProgress) as e:   # the gateway treats it as not confirmed and retries
        raise HTTPException(status_code=409, detail=str(e)) from e


@router.post("/api/v1/unload_model", response_model=AsyncOperationResponse)
async def unload_model(
    request: UnloadModelRequest,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    task_manager: TaskManager = Depends(get_task_manager),
    metadata_storage: MetadataStorage = Depends(get_metadata_storage),
    training_clients: Dict = Depends(get_training_clients),
):
    """Unload model and release GPU resources (Tinker SDK compatible).

    This endpoint is the Tinker-standard way to release model resources.
    Returns an async operation that can be polled via retrieve_future.
    The final result is an UnloadModelResponse with model_id and type fields.
    """
    model_id = request.model_id
    try:
        service.require_held(model_id, training_clients)   # an unknown model is 404 at submit, as delete_model's
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except CreateInProgress as e:   # the gateway treats it as not confirmed and retries
        raise HTTPException(status_code=409, detail=str(e)) from e
    request_id = generate_request_id()

    async def execute():
        await service.delete_model(
            model_id=model_id,
            training_clients=training_clients,
            metadata_storage=metadata_storage
        )
        # Return UnloadModelResponse format for retrieve_future
        return UnloadModelResponse(model_id=model_id).dict()

    # Create async task
    request_id = task_manager.create_task(
        request_id=request_id,
        operation="unload_model",
        model_id=model_id,
        payload=request.dict(),
        seq_id=request.seq_id,
        task_func=execute
    )

    return AsyncOperationResponse(
        request_id=request_id,
        model_id=model_id
    )


@router.post("/api/v1/get_info", response_model=GetInfoResponse)
async def get_info(
    request: GetInfoRequest,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    training_clients: Dict = Depends(get_training_clients)
):
    """Get model info for tokenizer initialization."""
    try:
        result = service.get_model_info(
            model_id=request.model_id,
            training_clients=training_clients
        )
        return GetInfoResponse(
            model_id=result["model_id"],
            model_data=ModelData(**result["model_data"]),
            is_lora=result["is_lora"],
            lora_rank=result["lora_rank"],
            model_name=result["model_name"],
            optimizer_config=result["optimizer_config"],
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/api/v1/get_tokenizer")
async def get_tokenizer(
    model_id: str,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    training_clients: Dict = Depends(get_training_clients)
):
    """Get tokenizer information."""
    try:
        result = service.get_tokenizer_info(
            model_id=model_id,
            training_clients=training_clients
        )
        return TokenizerInfo(
            vocab_size=result["vocab_size"],
            model_max_length=result["model_max_length"],
            pad_token_id=result["pad_token_id"],
            eos_token_id=result["eos_token_id"],
            bos_token_id=result["bos_token_id"],
            special_tokens=SpecialTokens(**result["special_tokens"]),
            hf_checkpoint=result["hf_checkpoint"]
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load tokenizer: {str(e)}") from e


def _training_run(metadata: Dict, checkpoints: CheckpointService) -> TrainingRunResponse:
    """A stored run as the SDK's TrainingRun; its last checkpoints come from the store, so a
    deleted or expired checkpoint is never reported as the one to resume from."""
    run = {**metadata, **checkpoints.latest_checkpoints(metadata["training_run_id"])}
    if run.get("user_metadata") is not None:   # absent on older runs
        run["user_metadata"] = str_metadata(run["user_metadata"])
    return TrainingRunResponse(**run)


@router.get("/api/v1/training_runs", response_model=TrainingRunsResponse)
async def list_training_runs(
    limit: int = Query(20, ge=1, le=MAX_PAGE_LIMIT),
    offset: int = Query(0, ge=0),
    access_scope: Literal["owned", "accessible"] = "owned",   # the SDK's own default; one owner here, so no filter
    _: None = Depends(verify_api_key_dep),
    _project: Optional[str] = Depends(known_project),
    service: ModelService = Depends(get_model_service),
    checkpoints: CheckpointService = Depends(get_checkpoint_service),
    metadata_storage: MetadataStorage = Depends(get_metadata_storage),
):
    """Every training run this server has recorded, live or deleted (a deleted run's
    checkpoints still resume). The server has one implicit owner and one project, as
    session search: access_scope does not filter, and a project_id other than the
    default one is a 404."""
    runs, total = service.list_training_runs(limit=limit, offset=offset, metadata_storage=metadata_storage)
    return TrainingRunsResponse(
        training_runs=[_training_run(m, checkpoints) for m in runs],
        cursor=Cursor(offset=offset, limit=limit, total_count=total),
    )


@router.get("/api/v1/training_runs/{model_id}", response_model=TrainingRunResponse)
async def get_training_run(
    model_id: str,
    _: None = Depends(verify_api_key_dep),
    service: ModelService = Depends(get_model_service),
    checkpoints: CheckpointService = Depends(get_checkpoint_service),
    metadata_storage: MetadataStorage = Depends(get_metadata_storage)
):
    """Get persistent training run metadata."""
    try:
        metadata = service.get_training_run_metadata(
            model_id=model_id,
            metadata_storage=metadata_storage
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return _training_run(metadata, checkpoints)
