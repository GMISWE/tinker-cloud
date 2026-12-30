"""
Response models for the training API.

This module defines Pydantic models for all API response payloads,
providing structured responses and documentation.
"""
import json
import math
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..checkpoints.kinds import CheckpointKind, CheckpointStatus
from ..core.tensor_values import DEFAULT_TENSOR_DTYPE, batched_layout, is_array, list_or_array
from .requests import CheckpointSearchCursor, CheckpointType


class AsyncOperationResponse(BaseModel):
    """Response for async operations returning a request_id."""

    request_id: str = Field(..., description="Request ID for tracking")
    model_id: Optional[str] = Field(default=None, description="Associated model ID")
    # Sampling submissions only: one id per sequence the request will return,
    # fixed at submission. SDK >= 0.25 stamps them onto SampledSequence.sequence_id
    # and refuses a sample result whose submission carried none.
    sample_sequence_ids: Optional[List[str]] = Field(default=None, description="Per-sequence ids (sampling only)")


class FutureStatus(BaseModel):
    """Status of an async future."""

    request_id: str = Field(..., description="Request ID")
    status: str = Field(..., description="Status: pending, completed, failed")
    result: Optional[Dict[str, Any]] = Field(default=None, description="Result data if completed")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    created_at: Optional[str] = Field(default=None, description="Creation timestamp")
    updated_at: Optional[str] = Field(default=None, description="Last update timestamp")


class ModelInfo(BaseModel):
    """Model configuration information."""

    model_name: str = Field(..., description="Model identifier/path")
    max_context_length: int = Field(..., description="Maximum context length")
    supports_lora: bool = Field(default=True, description="Whether LoRA is supported")


# what the server's own routes report, the engine's and the gateway's alike
HEALTH_VERSION = "3.1.0"
CAPABILITIES_VERSION = "3.1.0"
SERVER_FEATURES = ["gradient_accumulation", "lora", "checkpointing"]


class ServerCapabilities(BaseModel):
    """Server capabilities and supported models."""

    supported_models: List[ModelInfo] = Field(..., description="List of supported models")
    features: List[str] = Field(default_factory=list, description="Supported features")
    version: str = Field(default="3.0.0", description="API version")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy", description="Health status")
    version: str = Field(default="3.0.0", description="API version")
    timestamp: Optional[str] = Field(default=None, description="Current server time (ISO 8601, UTC)")
    ray_initialized: Optional[bool] = Field(default=None, description="Ray cluster initialization status")
    active_training_clients: Optional[int] = Field(default=None, description="Number of active training clients")
    model_ids: Optional[List[str]] = Field(default=None, description="List of active model IDs; null unless the caller sent a valid API key")
    model_created_at: Optional[Dict[str, str]] = Field(default=None, description="Each live model id -> when the engine accepted its create (ISO 8601, UTC); null unless the caller sent a valid API key")
    futures_count: Optional[int] = Field(default=None, description="Number of pending async operations")
    engines: Optional[List[Dict[str, Any]]] = Field(default=None, description="Gateway only: every registered engine, {name, state: UP or DOWN}, with `error` when an UP engine did not answer its /health in time")


class ResolveSamplerTargetResponse(BaseModel):
    """What a sampler is bound to: its model and the weight version its path pinned (None: live).
    model_id None: a base-model sampler, served by the engine from the base model with no adapter."""
    model_id: Optional[str]
    pinned_version: Optional[int] = None
    base_model: str


class ClientConfigResponse(BaseModel):
    """Feature flags the SDK (>= 0.25) fetches once at client construction
    (`POST /api/v1/client/config`). Fields the SDK does not know are ignored
    client-side; fields omitted here take the SDK's defaults. Every value
    below is the setting this server actually honours."""

    pjwt_auth_enabled: bool = Field(default=False, description="False: API keys only, no JWT exchange")
    proto_compress_fwdbwd: bool = Field(default=False, description="True only when the server can zstd-decompress bodies")
    custom_loss_server_side: bool = Field(default=False, description="False: the SDK runs custom losses client-side over forward_backward")
    sample_use_retrieve_futures: bool = Field(default=True, description="True: sample completions are delivered by per-session /retrieve_futures poller")
    sample_join_sampling_session: bool = Field(default=True, description="True: an unpickled SamplingClient gets its clone id from /join_sampling_session")
    use_pyqwest_transport: bool = Field(default=False, description="False: the SDK uses its httpx default transport")
    fwdbwd_max_chunk_bytes_count: int = Field(..., description="Estimated request bytes at which the SDK closes a forward/forward_backward chunk; the backend's TrainingBackend.FWDBWD_MAX_CHUNK_BYTES")

class ClientDynamicConfigResponse(BaseModel):
    """Flags the SDK refetches while running (`POST /api/v1/client/dynamic_config`)"""

    refresh_interval_sec: int = Field(default=300, description="SDK refetch cadence")
    sample_cancel_enabled: bool = Field(default=True, description="True: an abandoned sample future sends cancel_future")
    sample_cancel_max_batch_size: int = Field(default=64, description="Cancels the SDK dispatches in parallel per dtrain")

class SessionFutureCompletion(BaseModel):
    """One entry of the /retrieve_futures response (SDK FutureFinished | FutureFailed)."""

    state: Literal["finished", "failed"]
    request_id: str
    response_payload_uncompressed_size: Optional[int] = Field(
        default=None, description="Proto payload bytes of a finished sample; absent on failed"
    )

class SessionFuturesPollResponse(BaseModel):
    """Per session completion poll result( SDK type FuturesRetrieveResponse)."""
    
    completions: List[SessionFutureCompletion]
    cursor: int=Field(..., description="Pass back as prev_cursor on the next poll")


class TensorData(BaseModel):
    """Tensor data in serialized format. A backend returns `data` as a list or as a 1-D numpy
    array; an array reaches the proto view as its bytes."""

    data: list_or_array(List[float]) = Field(..., description="Flattened tensor data")
    shape: List[int] = Field(..., description="Tensor shape")
    dtype: str = Field(default=DEFAULT_TENSOR_DTYPE, description="Data type")

    @model_validator(mode="after")
    def _an_array_is_flat_and_of_the_stated_dtype(self) -> "TensorData":
        # the proto view takes an array's bytes as they are, and is then the only copy of its values
        if is_array(self.data) and (self.data.ndim != 1 or str(self.data.dtype) != self.dtype):
            raise ValueError(f"an array of shape {self.data.shape} and dtype {self.data.dtype} for a flat {self.dtype} tensor")
        return self


# Per-sample loss function output: named tensors ("logprobs", "logits", ...),
# exactly the SDK's LossFnOutput = Dict[str, TensorData].
LossFnOutput = Dict[str, TensorData]


class _Result(BaseModel):
    """Base for async-operation results: required fields are what the SDK
    requires; backend-specific extras (deferred, weight_version, ...) pass through."""

    model_config = ConfigDict(extra="allow")


# The SDK reduces forward/forward_backward metrics across chunks by the suffix
# of each key (`loss:sum`, `mfu:mean`) and raises on a bare name, so a bare key
# is refused here, where the backend's result enters the server.
# The set is the SDK's `REDUCE_MAP`. `unique` is for a value every chunk shares: the SDK keeps the first
# chunk's under the key and each further chunk's under the key plus `_1`, `_2`, ...
METRIC_REDUCTIONS = frozenset({"mean", "sum", "min", "max", "slack", "hash2", "unique"})


def _refuse_non_finite(numbers: Dict[str, float]) -> None:
    """Raises ValueError naming every key of `numbers` whose value is inf or NaN: a loss or a gradient
    norm that is not finite is a failed operation, not a number the server reports."""
    bad = {key: value for key, value in numbers.items() if not math.isfinite(value)}
    if bad:
        raise ValueError(f"{bad} are not finite")


class ForwardBackwardResult(_Result):
    """Result from forward-backward pass (SDK ForwardBackwardOutput)."""

    loss_fn_output_type: str = Field(..., description="Loss function type")
    loss_fn_outputs: List[LossFnOutput] = Field(..., description="Per-sample outputs")
    metrics: Dict[str, float] = Field(default_factory=dict, description="Training metrics, keys `name:reduction`")

    @field_validator("metrics")
    @classmethod
    def _keys_carry_a_reduction(cls, metrics: Dict[str, float]) -> Dict[str, float]:
        # split at the first colon: the SDK splits a key into exactly a name and a reduction, so what
        # follows a second colon is no reduction
        bad = [k for k in metrics if not k.partition(":")[0] or k.partition(":")[2] not in METRIC_REDUCTIONS]
        if bad:
            raise ValueError(
                f"metric keys {bad} lack a `:reduction` suffix (one of {sorted(METRIC_REDUCTIONS)}) "
                "after a name with no colon")
        return metrics

    @field_validator("metrics")
    @classmethod
    def _every_metric_is_finite(cls, metrics: Dict[str, float]) -> Dict[str, float]:
        _refuse_non_finite(metrics)
        return metrics

    @field_validator("loss_fn_outputs")
    @classmethod
    def _a_field_is_one_batched_tensor(cls, outputs: List[LossFnOutput]) -> List[LossFnOutput]:
        """The proto view, the only form the SDK reads, carries a field of all datums as one tensor."""
        for name in {name for datum in outputs for name in datum}:
            batched_layout(name, ((datum[name].dtype, datum[name].shape) for datum in outputs if name in datum))
        return outputs


class ForwardResult(ForwardBackwardResult):
    """Forward pass result (same shape, type='forward')."""

    type: str = Field(default="forward", description="Operation type")


class OptimStepResult(_Result):
    """Result from optimizer step (SDK OptimStepResponse)."""

    metrics: Dict[str, float] = Field(default_factory=dict, description="Step metrics (grad_norm mirrored here)")
    loss_fn_outputs: Optional[List[LossFnOutput]] = Field(
        default=None, description="Per-sample outputs when the backend defers them to the step")
    grad_norm: Optional[float] = Field(default=None, description="Gradient norm")
    success: bool = Field(default=True, description="Whether step succeeded")

    @model_validator(mode="after")
    def _the_gradient_norm_is_finite(self) -> "OptimStepResult":
        # the norm only: a backend whose step also computes its loss has taken the step by the time
        # another metric is known, and a refusal over that metric would report a taken step as failed
        # a backend reports it as the field, as the metric, or as the metric with a reduction
        norms = {f"metrics.{key}": value for key, value in self.metrics.items() if key.partition(":")[0] == "grad_norm"}
        if self.grad_norm is not None:
            norms["grad_norm"] = self.grad_norm
        _refuse_non_finite(norms)
        return self


class CreateModelResult(_Result):
    """Result from create_model (SDK CreateModelResponse)."""

    model_id: str = Field(..., description="Model ID")
    type: Literal["create_model"] = "create_model"


class SaveWeightsResult(_Result):
    """Result from save_weights (SDK SaveWeightsResponse)."""

    path: str = Field(..., description="tinker:// URI of the checkpoint")
    type: Literal["save_weights"] = "save_weights"


class SaveWeightsExternalResult(_Result):
    """Result from save_weights_external (SDK SaveWeightsExternalResponseInternal)."""

    path: str = Field(..., description="tinker://<model_id>/external_weights/<name>")
    size_bytes: int = Field(..., description="Bytes under the checkpoint root")
    type: Literal["save_weights_external"] = "save_weights_external"


class LoadWeightsResult(_Result):
    """Result from load_weights (SDK LoadWeightsResponse)."""

    path: Optional[str] = Field(default=None, description="Path that was loaded")
    type: Literal["load_weights"] = "load_weights"


class CheckpointInfo(BaseModel):
    """Checkpoint save information."""

    path: str = Field(..., description="Checkpoint path (tinker:// URI)")
    created_at: str = Field(..., description="Creation timestamp")
    model_id: str = Field(..., description="Associated model ID")
    type: str = Field(default="save_weights", description="Checkpoint type")


class SamplingSequence(_Result):
    """Generated sequence from sampling (SDK SampledSequence)."""

    stop_reason: str = Field(..., description="Reason for stopping: stop or length")
    tokens: List[int] = Field(..., description="Generated token IDs")
    logprobs: Optional[List[float]] = Field(default=None, description="Log probabilities")
    text: Optional[str] = Field(default=None, description="Decoded text")
    # One row per sampled token: up to k (token_id, logprob) best first, or None.
    topk_sample_logprobs: Optional[List[Optional[List[Tuple[int, float]]]]] = Field(
        default=None, description="Top-k logprobs per sampled token"
    )


class SampleResult(_Result):
    """Result from sampling operation (SDK SampleResponse)."""

    sequences: List[SamplingSequence] = Field(..., description="Generated sequences")
    type: str = Field(default="sample", description="Operation type")
    prompt_logprobs: Optional[List[Optional[float]]] = Field(
        default=None,
        description="Prompt log probabilities (None for first token)"
    )
    # One row per prompt token: up to k (token_id, logprob) best first, or None
    # (position 0, and positions before a prompt_logprobs_last_n suffix).
    topk_prompt_logprobs: Optional[List[Optional[List[Tuple[int, float]]]]] = Field(
        default=None, description="Top-k logprobs per prompt token"
    )
    # ver(S) certificate (A4, specs/012): version actually served vs latest.
    # None on backends that don't stamp versions.
    weight_version: Optional[int] = Field(
        default=None, description="Weight version the sampler served (ver(S))"
    )
    latest_weight_version: Optional[int] = Field(
        default=None, description="Latest trained weight version at serve time"
    )


class SpecialTokens(BaseModel):
    """Tokenizer special tokens."""
    pad_token: Optional[str] = Field(default=None, description="Padding token")
    eos_token: Optional[str] = Field(default=None, description="End of sequence token")
    bos_token: Optional[str] = Field(default=None, description="Beginning of sequence token")
    unk_token: Optional[str] = Field(default=None, description="Unknown token")


class TokenizerInfo(BaseModel):
    """Tokenizer information (new format)."""
    tokenizer_type: str = Field(default="HuggingFace", description="Tokenizer type")
    vocab_size: int = Field(..., description="Vocabulary size")
    model_max_length: int = Field(..., description="Maximum sequence length")
    pad_token_id: Optional[int] = Field(default=None, description="Padding token ID")
    eos_token_id: Optional[int] = Field(default=None, description="End of sequence token ID")
    bos_token_id: Optional[int] = Field(default=None, description="Beginning of sequence token ID")
    special_tokens: SpecialTokens = Field(..., description="Special tokens")
    hf_checkpoint: str = Field(..., description="HuggingFace checkpoint path")


class ModelInfoResponse(BaseModel):
    """Detailed model information."""

    model_id: str = Field(..., description="Model ID")
    base_model: str = Field(..., description="Base model path")
    lora_config: Optional[Dict[str, Any]] = Field(default=None, description="LoRA configuration")
    parallelism_config: Optional[Dict[str, Any]] = Field(default=None, description="Parallelism settings")
    created_at: str = Field(..., description="Creation timestamp")
    status: str = Field(..., description="Current status")


class TrainingRun(BaseModel):
    """Training run metadata."""

    training_run_id: str = Field(..., description="Training run ID")
    model_id: str = Field(..., description="Associated model ID")
    base_model: str = Field(..., description="Base model path")
    checkpoints: List[str] = Field(default_factory=list, description="List of checkpoint names")
    created_at: str = Field(..., description="Creation timestamp")
    updated_at: str = Field(..., description="Last update timestamp")


class CleanupResult(BaseModel):
    """Result from cleanup operation."""

    futures_cleaned: int = Field(..., description="Number of futures cleaned")
    message: str = Field(..., description="Status message")


class ErrorResponse(BaseModel):
    """Error response."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error information")
    request_id: Optional[str] = Field(default=None, description="Associated request ID")


# ============= Model Info Responses =============

class ModelData(BaseModel):
    """Model metadata."""
    arch: str = Field(..., description="Model architecture")
    model_name: str = Field(..., description="HuggingFace model path")


class GetInfoResponse(BaseModel):
    """Model info response."""
    type: str = Field(default="get_info", description="Response type")
    model_id: str = Field(..., description="Model ID")
    model_data: ModelData = Field(..., description="Model metadata")
    is_lora: bool = Field(..., description="Whether LoRA is enabled")
    lora_rank: Optional[int] = Field(default=None, description="LoRA rank if enabled")
    model_name: str = Field(..., description="Model name")
    optimizer_config: Dict[str, Any] = Field(..., description="The model's optimizer family as recorded at create")


class DeleteModelResponse(BaseModel):
    """Delete model response."""
    model_id: str = Field(..., description="Deleted model ID")
    status: str = Field(default="deleted", description="Deletion status")
    message: str = Field(..., description="Deletion details")
    resources_freed: List[str] = Field(default_factory=list, description="List of freed resources")


class UnloadModelResponse(_Result):
    """Unload model response (Tinker SDK compatible).

    This is the Tinker-standard response for releasing model resources.
    Simpler than DeleteModelResponse to match Tinker SDK expectations.
    """
    model_id: str = Field(..., description="Unloaded model ID")
    type: Optional[str] = Field(default="unload_model", description="Response type")


# ============= Training Run Responses =============

CHECKPOINT_TYPES: Dict[CheckpointKind, CheckpointType] = {
    CheckpointKind.WEIGHTS: "training",
    CheckpointKind.SAMPLER_WEIGHTS: "sampler",
    CheckpointKind.EXTERNAL_WEIGHTS: "external",
}


class Checkpoint(BaseModel):
    """A checkpoint in the SDK's Checkpoint shape, plus `status` (an extension: the SDK
    ignores it). Every route that reports a checkpoint returns this model. Nothing is
    published here, so `public` always holds the SDK's own default."""
    checkpoint_id: str = Field(..., description="<kind>/<name>")
    checkpoint_type: CheckpointType = Field(..., description="The SDK's CheckpointType")
    time: str = Field(..., description="Creation timestamp (ISO 8601)")
    tinker_path: str = Field(..., description="tinker:// path of the checkpoint")
    size_bytes: Optional[int] = Field(..., description="Bytes under the checkpoint's root; None when the root is gone")
    status: CheckpointStatus = Field(..., description="Save state")
    expires_at: Optional[str] = Field(..., description="Expiry (None = never expires)")
    public: Literal[False] = Field(default=False, description="Whether the checkpoint is public (never, here)")
    user_metadata: Optional[Dict[str, str]] = Field(default=None, description="User-provided checkpoint metadata")
    base_model: Optional[str] = Field(default=None, description="The checkpoint's stored training-run base model")


def str_metadata(user_metadata: Dict[str, Any]) -> Dict[str, str]:
    """Session and run creates accept JSON values, but the SDK reads dict[str, str].
    Search matches against the same encoding."""
    return {k: v if isinstance(v, str) else json.dumps(v) for k, v in user_metadata.items()}


class TrainingRunResponse(BaseModel):
    """Training run metadata response."""
    training_run_id: str = Field(..., description="Training run ID")
    base_model: str = Field(..., description="Base model path")
    model_owner: str = Field(default="kgateway-user", description="Model owner")
    is_lora: bool = Field(..., description="Whether LoRA is enabled")
    corrupted: bool = Field(default=False, description="Whether run is corrupted")
    lora_rank: Optional[int] = Field(..., description="LoRA rank if enabled, null otherwise")
    last_request_time: str = Field(..., description="Last access time")
    last_checkpoint: Optional[Checkpoint] = Field(default=None, description="Latest loadable training checkpoint")
    last_sampler_checkpoint: Optional[Checkpoint] = Field(default=None, description="Latest loadable sampler checkpoint")
    user_metadata: Optional[Dict[str, str]] = Field(default=None, description="Metadata attached to this training run")


class Cursor(BaseModel):
    """Offset pagination, as the SDK's Cursor."""
    offset: int = Field(..., description="Offset of this page")
    limit: int = Field(..., description="Page size requested")
    total_count: int = Field(..., description="Items across all pages")


class TrainingRunsResponse(BaseModel):
    """GET /api/v1/training_runs (SDK TrainingRunsResponse)."""
    training_runs: List[TrainingRunResponse] = Field(..., description="This page of training runs")
    cursor: Cursor = Field(..., description="Pagination")


class CheckpointsListResponse(BaseModel):
    """GET .../checkpoints (SDK CheckpointsListResponse); a run's own list is unpaginated (cursor None)."""
    checkpoints: List[Checkpoint] = Field(..., description="Newest first")
    cursor: Optional[Cursor] = Field(..., description="Pagination, or None for one run's full list")


class CheckpointSearchResponse(BaseModel):
    """One SDK checkpoint-search page with its next cursor (None once exhausted)."""
    checkpoints: List[Checkpoint]
    next_cursor: Optional[CheckpointSearchCursor] = None


# ============= Sampling Responses =============

class CreateSamplingClientResult(_Result):
    """Create sampling client result."""
    sampling_client_id: str = Field(..., description="Sampling client ID")
    model_path: str = Field(..., description="Model path")
    status: str = Field(default="ready", description="Client status")


class SamplerCreated(BaseModel):
    """What an engine tells the gateway of an ephemeral sampler it minted (SAMPLER_CREATED_HEADER)."""
    sampler_id: str
    model_id: str
    pinned_version: Optional[int]
    model_path: str
    base_model: str   # a sampler without a base model is no sampler


class SaveWeightsForSamplerResult(_Result):
    """Save weights for sampler result."""
    type: str = Field(default="save_weights_for_sampler", description="Response type")
    path: Optional[str] = Field(default=None, description="Tinker URI path (for persistent saves)")
    sampling_session_id: Optional[str] = Field(default=None, description="Sampling session ID (for ephemeral saves)")
    uri: Optional[str] = Field(default=None, description="Identity of the saved sampler weights, ephemeral saves included")
    step: Optional[int] = Field(default=None, description="The store's per-model save counter (None for ephemeral)")
    name: Optional[str] = Field(default=None, description="Checkpoint name")
    status: str = Field(default="completed", description="Operation status")
    sampler_created: Optional[SamplerCreated] = Field(default=None, description="Ephemeral saves only. For the gateway: no poll's body holds it")


# ============= Other Responses =============

class DeprecatedEndpointError(BaseModel):
    """Deprecated endpoint error."""
    error: str = Field(..., description="Error message")
    reason: str = Field(..., description="Why deprecated")
    solution: Dict[str, Any] = Field(..., description="How to achieve same result")


# ============= Session Responses =============

class CreateSessionResponse(BaseModel):
    """Response from session creation."""
    type: str = Field(default="create_session", description="Response type")
    session_id: str = Field(..., description="Generated session ID")
    info_message: Optional[str] = Field(default=None, description="Info message")
    warning_message: Optional[str] = Field(default=None, description="Warning message")
    error_message: Optional[str] = Field(default=None, description="Error message")


class SessionHeartbeatResponse(BaseModel):
    """Response from session heartbeat."""
    type: str = Field(default="session_heartbeat", description="Response type")


class CreateSamplingSessionResponse(BaseModel):
    """Response from creating a sampling session."""
    type: str = Field(default="create_sampling_session", description="Response type")
    sampling_session_id: str = Field(..., description="Generated sampling session ID")


class JoinSamplingSessionResponse(BaseModel):
    """Response from joining a sampling session."""
    type: str = Field(default="join_sampling_session", description="Response type")
    client_counter: int = Field(..., description="Client id unique within the sampling session; the creator is 0")


class FinishSessionResponse(BaseModel):
    """Response from finishing a session: the recorded (first-wins) reason."""
    type: str = Field(default="finish_session", description="Response type")
    session_id: str = Field(..., description="Finished session")
    reason: str = Field(..., description="Recorded terminal outcome")
    detail: Optional[str] = Field(default=None, description="Recorded explanation")
    finished_at: str = Field(..., description="ISO 8601 time the session was first finished")


class GetSessionResponse(BaseModel):
    """Response for getting session details."""
    training_run_ids: List[str] = Field(..., description="List of model IDs associated with this session")
    sampler_ids: List[str] = Field(..., description="List of sampler IDs associated with this session")
    user_metadata: Optional[Dict[str, str]] = Field(default=None, description="Metadata the client attached at create_session; values as strings")
    display_name: Optional[str] = Field(default=None, description="The name given at create_session; None when none was")


class SessionSummary(BaseModel):
    """One search result (SDK types/session_summary.py)."""
    session_id: str
    created_at: str
    owner: str
    project_id: str
    status: Optional[Dict[str, Any]] = Field(default=None, description="SDK SessionStatus: active or client_finished here")
    checkpoints_count: int
    display_name: Optional[str] = None
    user_metadata: Optional[Dict[str, str]] = None
    checkpoint_storage_bytes: Optional[int] = Field(default=None, description="Not tracked by this server")


class SessionSearchResponse(BaseModel):
    """One page of search results, newest first."""
    sessions: List[SessionSummary]
    next_cursor: Optional[Dict[str, str]] = None


class ListSessionsResponse(BaseModel):
    """Response for listing sessions."""
    sessions: List[str] = Field(..., description="List of session IDs")


class GetSamplerResponse(BaseModel):
    """Response for getting sampler details."""
    sampler_id: str = Field(..., description="The sampler ID (sampling_session_id)")
    base_model: str = Field(..., description="The base model name")
    model_path: Optional[str] = Field(default=None, description="Optional model path")


# ============= Billing Responses =============

class CheckpointStorageUsageItem(BaseModel):
    """One row of current checkpoint storage; this server reports a single aggregate row."""
    project_id: Optional[str] = Field(default=None, description="Echo of the project_id filter")
    org_user_urn: Optional[str] = Field(default=None, description="Not tracked by this server")
    user_email: Optional[str] = Field(default=None, description="Not tracked by this server")
    user_name: Optional[str] = Field(default=None, description="Not tracked by this server")
    checkpoint_count: int = Field(..., description="Completed, non-ephemeral checkpoints")
    size_bytes: int = Field(..., description="Bytes under those checkpoints' roots")
    size_gigabytes: float = Field(..., description="size_bytes / 2**30")
    estimated_monthly_cost_usd: Optional[float] = Field(default=None, description="No rate is configured")


class CurrentCheckpointStorageUsageResponse(BaseModel):
    """GET /api/v1/billing/usage/checkpoints/current."""
    effective_rate_usd_per_gigabyte_month: Optional[float] = Field(default=None, description="No rate is configured")
    data: List[CheckpointStorageUsageItem] = Field(..., description="Usage rows")


# ============= Weights Info Responses =============

class WeightsInfoResponse(BaseModel):
    """Minimal information for loading checkpoints (matches Tinker API)."""
    base_model: str = Field(..., description="Base model path")
    is_lora: bool = Field(..., description="Whether LoRA is enabled")
    lora_rank: Optional[int] = Field(default=None, description="LoRA rank if enabled")
    train_unembed: Optional[bool] = Field(..., description="Whether the LoRA was asked to train the unembedding; null without LoRA")
    train_mlp: Optional[bool] = Field(..., description="Whether the LoRA was asked to train the MLP layers; null without LoRA")
    train_attn: Optional[bool] = Field(..., description="Whether the LoRA was asked to train the attention layers; null without LoRA")
    optimizer_config: Dict[str, Any] = Field(..., description="The model's optimizer family as recorded at create")


# ============= Result validation at the futures boundary =============

# operation name (TaskManager) -> model a completed result must satisfy
RESULT_MODELS: Dict[str, type] = {
    "create_model": CreateModelResult,
    "forward": ForwardResult,
    "forward_backward": ForwardBackwardResult,
    "optim_step": OptimStepResult,
    "save_weights": SaveWeightsResult,
    "save_weights_for_sampler": SaveWeightsForSamplerResult,
    "save_weights_external": SaveWeightsExternalResult,
    "load_weights": LoadWeightsResult,
    "sample": SampleResult,
    "asample": SampleResult,
    "create_sampling_client": CreateSamplingClientResult,
    "unload_model": UnloadModelResponse,
}


class ResultShapeError(ValueError):
    """A backend/service returned a result the operation's response model rejects."""


def validate_result(operation: str, result: Any) -> Dict[str, Any]:
    """Check `result` against the operation's response model and return it as a
    plain dict. Only fields present in the input (plus coercions) are emitted,
    so the wire shape is unchanged for a well-formed result. Operations without
    a registered model pass through untouched."""
    model = RESULT_MODELS.get(operation)
    if model is None:
        return result
    try:
        parsed = model.model_validate(result)
    except ValidationError as e:
        errs = "; ".join(f"{'.'.join(str(x) for x in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()[:5])
        raise ResultShapeError(f"{operation} result does not match {model.__name__}: {errs}") from None
    return parsed.model_dump(exclude_unset=True)
