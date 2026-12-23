"""
Health Router - System Health and Capabilities

Simple router for health checks and server capabilities.
No service layer needed - just queries system state.
"""
import logging
import ray
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, Request

# from ..models.responses import ClientConfigResponse, HealthResponse, ServerCapabilities, ModelInfo
from ..models.responses import (
    CAPABILITIES_VERSION,
    HEALTH_VERSION,
    SERVER_FEATURES,
    ClientConfigResponse,
    ClientDynamicConfigResponse,
    HealthResponse,
    ServerCapabilities,
    ModelInfo,
)
from ..core.dependencies import (
    verify_api_key_dep,
    get_auth,
    get_runtime,
    get_config,
    get_training_service,
)
from ..core.task_manager import TaskManager
from ..services.training_service import TrainingService
from .body_encoding import zstd_available

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(
    tags=["health"]
)


@router.get("/health", response_model=HealthResponse)
@router.get("/api/v1/health", response_model=HealthResponse)
async def health(request: Request):
    """Health for probes (keyless) and clients: live model ids, and when each was created, only for a
    caller holding the API key."""
    training_clients = get_runtime(request).training_clients
    auth = get_auth(request)
    keyed = auth.is_valid(auth.key_in(request.headers))
    return HealthResponse(
        status="healthy",
        version=HEALTH_VERSION,
        timestamp=datetime.now(timezone.utc).isoformat(),
        ray_initialized=ray.is_initialized(),
        active_training_clients=len(training_clients),
        model_ids=list(training_clients.keys()) if keyed else None,
        model_created_at={m: c["created_at"] for m, c in training_clients.items()} if keyed else None,
        futures_count=TaskManager.inflight_count()
    )


@router.get("/api/v1/healthz")
async def healthz():
    """Readiness probe in the SDK's shape (`HealthResponse.status` is the literal "ok")."""
    return {"status": "ok"}


@router.post("/api/v1/client/config", response_model=ClientConfigResponse)
async def client_config(service: TrainingService = Depends(get_training_service)):
    """Feature flags for the connecting SDK (>= 0.25 fetches this once at
    construction and fails without it). The body carries the SDK version;
    every client gets the same flags."""
    return ClientConfigResponse(
        fwdbwd_max_chunk_bytes_count=service.backend.FWDBWD_MAX_CHUNK_BYTES,
        proto_compress_fwdbwd=zstd_available(),
        sample_use_retrieve_futures=True,
        sample_join_sampling_session=True,
    )
    
@router.post("/api/v1/client/dynamic_config", response_model=ClientDynamicConfigResponse)
async def client_dynamic_config(request: Request):
    """Flags a live SDK refetches every refresh_interval_sec, Without this
    endpoint the SDK keeps its defaults, under which it never sends
    cancel_future for an abandoned sample. """
    return ClientDynamicConfigResponse()

@router.get("/api/v1/get_server_capabilities", response_model=ServerCapabilities)
async def get_server_capabilities(
    request: Request,
    _: None = Depends(verify_api_key_dep)
):
    """Get server capabilities - refactored with config and typed response"""
    config = get_config(request)

    supported_models = [
        ModelInfo(
            model_name=model.model_name,
            max_context_length=model.max_context_length,
            supports_lora=model.supports_lora
        )
        for model in config.supported_models
    ]

    return ServerCapabilities(
        supported_models=supported_models,
        features=SERVER_FEATURES,
        version=CAPABILITIES_VERSION
    )


@router.post("/api/v1/telemetry")
async def send_telemetry(request: Request):
    """
    Telemetry endpoint - stub that accepts and discards data.

    No API key verification needed - telemetry is optional and non-critical.
    """
    return {"status": "accepted"}
