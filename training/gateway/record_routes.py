"""The SDK's reads of durable records, answered at the gateway (`records.py`)."""
import time
from datetime import datetime, timezone
from typing import Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from ..config import ExternalWeightsConfig
from ..models.requests import MAX_PAGE_LIMIT, CheckpointSearchRequest, WeightsInfoRequest, require_known_projects
from ..models.responses import (
    CheckpointSearchResponse,
    CheckpointsListResponse,
    CheckpointStorageUsageItem,
    CurrentCheckpointStorageUsageResponse,
    Cursor,
    TrainingRunResponse,
    TrainingRunsResponse,
    WeightsInfoResponse,
)
from ..utils import signed_urls
from .records import DurableRecords

GIGABYTE = 2 ** 30


def _require_known(project_id: Optional[str]) -> None:
    if project_id is not None:
        require_known_projects([project_id])   # UnknownProject: 404 (app.py)


def add_record_routes(app: FastAPI, records: DurableRecords, external: ExternalWeightsConfig) -> None:
    """An empty signing key signs URLs anyone can forge; load_config gives development a key of the process's own."""
    if not external.url_signing_key:
        raise ValueError("no URL signing key; build the configuration with load_config")

    @app.get("/api/v1/training_runs", response_model=TrainingRunsResponse)
    async def list_training_runs(limit: int = Query(20, ge=1, le=MAX_PAGE_LIMIT),
                           offset: int = Query(0, ge=0, le=2**63 - MAX_PAGE_LIMIT),   # the state server's integers end there
                           access_scope: Literal["owned", "accessible"] = "owned",   # the SDK's own default
                           project_id: Optional[str] = None):
        """Every training run this server has recorded, live or deleted (a deleted run's checkpoints still
        resume). The server has one implicit owner, so access_scope does not filter."""
        _require_known(project_id)
        runs, total = await records.training_runs(limit, offset)
        return TrainingRunsResponse(training_runs=runs, cursor=Cursor(offset=offset, limit=limit, total_count=total))

    @app.get("/api/v1/training_runs/{model_id}", response_model=TrainingRunResponse)
    async def get_training_run(model_id: str):
        return await records.training_run(model_id)

    @app.get("/api/v1/training_runs/{model_id}/checkpoints", response_model=CheckpointsListResponse)
    async def list_checkpoints(model_id: str):
        """Checkpoints of a training run, unpaginated."""
        return Response(await records.checkpoints_of(model_id), media_type="application/json")

    @app.get("/api/v1/checkpoints", response_model=CheckpointsListResponse)
    async def list_user_checkpoints(limit: int = Query(100, ge=1, le=MAX_PAGE_LIMIT), offset: int = Query(0, ge=0)):
        """Every training run's checkpoints (list_user_checkpoints; `tinker checkpoint list` with no run id).
        Owners are not tracked, so a key sees every run's checkpoints."""
        page, total = await records.checkpoints(limit, offset)
        return CheckpointsListResponse(checkpoints=page, cursor=Cursor(offset=offset, limit=limit, total_count=total))

    @app.post("/api/v1/checkpoints/search", response_model=CheckpointSearchResponse)
    async def search_checkpoints(request: CheckpointSearchRequest):
        return await records.search(request)

    @app.get("/api/v1/billing/usage/checkpoints/current", response_model=CurrentCheckpointStorageUsageResponse)
    async def current_checkpoint_storage_usage(project_id: Optional[str] = None):
        """One row aggregating every completed persistent checkpoint: the server has one project. No storage rate
        is configured, so rate and cost are null."""
        _require_known(project_id)
        count, size_bytes = await records.usage()
        return CurrentCheckpointStorageUsageResponse(
            effective_rate_usd_per_gigabyte_month=None,
            data=[CheckpointStorageUsageItem(project_id=project_id, checkpoint_count=count, size_bytes=size_bytes,
                                             size_gigabytes=size_bytes / GIGABYTE, estimated_monthly_cost_usd=None)])

    @app.post("/api/v1/weights_info", response_model=WeightsInfoResponse)
    async def weights_info(request: WeightsInfoRequest):
        """What create_training_client_from_state needs to know of a completed checkpoint of any kind."""
        return await records.weights_info(request.tinker_path)

    @app.get("/api/v1/training_runs/{model_id}/checkpoints/external_weights/{name}/external_weights_urls")
    async def external_weights_urls(model_id: str, name: str, request: Request):
        """One signed URL per file of a completed external_weights checkpoint (SDK ExternalWeightsUrlsResponse).
        The SDK sends the checkpoint id `external_weights/<name>` unencoded, hence the literal segment above."""
        exp = int(time.time()) + external.url_ttl_s
        base = external.public_base_url or str(request.base_url).rstrip("/")
        # a checkpoint name is one path segment and may hold "%", "#" or "?": escaped, the URL opens in any
        # client and the route decodes it back to the names the signature covers
        urls = {
            relpath: f"{base}/api/v1/external_weights/{quote(model_id, safe='')}/{quote(name, safe='')}/{quote(relpath)}"
                     f"?exp={exp}&sig={signed_urls.sign(external.url_signing_key, model_id, name, relpath, exp)}"
            for relpath in await records.external_files(model_id, name)
        }
        return {"urls": urls, "expires": datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()}

    @app.get("/api/v1/external_weights/{model_id}/{name}/{relpath:path}")
    async def download_external_weights_file(model_id: str, name: str, relpath: str, exp: int, sig: str):
        """One file of an external_weights checkpoint. The signed URL is the credential (no API key); a bad or
        expired signature is 404, like an object store's presigned GET."""
        if not signed_urls.verify(external.url_signing_key, model_id, name, relpath, exp, sig):
            raise HTTPException(status_code=404, detail="invalid or expired download URL")
        files = await records.external_files(model_id, name)
        if relpath not in files:
            raise HTTPException(status_code=404, detail=f"no file {relpath!r} in external_weights/{name} of {model_id}")
        return FileResponse(files[relpath], filename=files[relpath].name, media_type="application/octet-stream")
