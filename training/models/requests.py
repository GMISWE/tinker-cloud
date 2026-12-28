"""
Request models for the training API.

This module defines Pydantic models for all API request payloads,
providing validation and documentation.
"""
import math
import struct
from typing import Annotated, Any, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Tuple, Union

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, ValidationError, validator, model_validator

from ..core.tensor_values import is_array, list_or_array

# loss_fn_config values: numbers, or text on the keys core.loss_registry declares
# as text (the SDK's loss_fn_config_v2 carries both).
# Preserve booleans so the registry can reject them instead of seeing 0.0/1.0.
LossFnConfig = Dict[str, Union[float, str, bool]]

# Token ids as the wire carries them. StrictInt: a bool, a string or a float is refused, not taken as an id
# (lax int read `true` as id 1 and `"7"` or `7.0` as id 7). ge=0: no vocabulary has a negative id; a torch
# embedding raises IndexError on one and MLX counts it from the end of the vocabulary.
TokenIds = List[Annotated[StrictInt, Field(ge=0)]]

# The SDK's CheckpointType, shared by search requests and checkpoint responses.
CheckpointType = Literal["training", "sampler", "external"]


class LoraConfig(BaseModel):
    """LoRA (Low-Rank Adaptation) configuration."""

    rank: int = Field(default=0, ge=0, description="LoRA rank (0 = no LoRA)")
    alpha: Optional[int] = Field(default=None, ge=0, description="LoRA alpha parameter (defaults to rank if not set)")
    dropout: float = Field(default=0.0, ge=0.0, le=1.0, description="LoRA dropout rate")
    seed: Optional[int] = Field(default=None, description="Random seed for LoRA")
    train_unembed: bool = Field(default=True, description="Train unembedding layer")
    train_mlp: bool = Field(default=True, description="Train MLP layers")
    train_attn: bool = Field(default=True, description="Train attention layers")


class ParallelismConfig(BaseModel):
    """Model parallelism configuration."""

    tensor_parallel_size: int = Field(default=1, ge=1, le=8, description="Tensor parallelism degree")
    pipeline_parallel_size: int = Field(default=1, ge=1, le=8, description="Pipeline parallelism degree")
    num_gpus: Optional[int] = Field(default=None, ge=1, le=128, description="Total number of GPUs (auto-detected if not set)")


OPTIMIZER_FAMILIES = ("adamw", "dimuon")   # what the wire can name; a backend serves a subset (SUPPORTED_OPTIMIZERS)


class OptimizerConfig(BaseModel):
    """Optimizer identity, fixed at model creation (SDK `optimizer_config`): the
    family and, for dimuon, the version of TinkerCloud's stand-in for the
    unpublished algorithm. The router calls `check()`; the service then refuses
    a family the backend does not declare."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(default="adamw", description="Optimizer family")
    version: Optional[StrictInt] = Field(default=None, description="Family version; dimuon serves 1 only")

    def check(self) -> None:
        """Raises ValueError (a 400) for a family the wire does not define or a version it does not serve."""
        if self.type not in OPTIMIZER_FAMILIES:
            raise ValueError(f"optimizer_config.type {self.type!r} is not an optimizer family; "
                             f"{' and '.join(repr(f) for f in OPTIMIZER_FAMILIES)} are")
        if self.type == "dimuon" and self.version != 1:
            raise ValueError(f"optimizer_config.version {self.version!r} is not served for dimuon; version 1 is")
        if self.type == "adamw" and self.version is not None:
            raise ValueError("optimizer_config.version is not a field of adamw")

    def record(self) -> Dict[str, Any]:
        """The form recorded with the model and its checkpoints and echoed by get_info / weights_info."""
        return {"type": self.type} if self.version is None else {"type": self.type, "version": self.version}


class CreateModelRequest(BaseModel):
    """Request to create a new training client."""

    # Session tracking (required for session management)
    session_id: str = Field(..., description="Session ID (required)")
    model_seq_id: int = Field(..., description="Model sequence ID within session (required)")
    user_metadata: Optional[Dict[str, Any]] = Field(default=None, description="User-provided metadata")

    # Model configuration. Everything the server can read from the model's own
    # config or its backend configuration is not on the wire (specs/025, D17):
    # context length, batch shape, classification head, debug/staleness knobs.
    base_model: str = Field(..., description="HF model id or local model directory")
    lora_config: Optional[LoraConfig] = Field(default=None, description="LoRA configuration")
    optimizer_config: OptimizerConfig = Field(default_factory=OptimizerConfig, description="Optimizer family, fixed for the model's life")
    parallelism_config: Optional[ParallelismConfig] = Field(default=None, description="Parallelism settings (server-side callers only)")


class DeleteModelRequest(BaseModel):
    """Request to delete a training client."""

    model_id: str = Field(..., description="Model ID to delete")


# A sequence number a request carries. A per-model seq_id goes into an SQLite INTEGER column of the futures table: past
# its 64-bit range the insert raises OverflowError, a 500, so the request refuses it, and load_weights' model_seq_id
# alike. The proto wire carries seq_id as an int32; JSON takes any integer.
SeqId = Annotated[Optional[int], Field(ge=-2**63, le=2**63 - 1)]


class UnloadModelRequest(BaseModel):
    """Request to unload a model (Tinker SDK compatible).

    This is the Tinker-standard way to release model resources.
    Functionally equivalent to DeleteModelRequest.
    """

    model_id: str = Field(..., description="Model ID to unload")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")
    type: str = Field(default="unload_model", description="Request type")


# The longest a stored thing is kept: a checkpoint's ttl, and the age past which cleanup_futures removes a future.
TEN_YEARS_S = 10 * 365 * 24 * 3600

# ttl bounds the SDK documents for checkpoint saves: 1 hour to 10 years.
CheckpointTTL = Annotated[Optional[int], Field(ge=3600, le=TEN_YEARS_S)]


class SaveWeightsRequest(BaseModel):
    """Request to save model weights."""

    model_id: str = Field(..., description="Model ID")
    path: Optional[str] = Field(default=None, description="Checkpoint name/path")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")
    ttl_seconds: CheckpointTTL = Field(
        default=None,
        description="Checkpoint lifetime in seconds (None = never expires)",
    )
    overwrite: bool = Field(default=False, description="Replace an existing checkpoint with the same name")
    user_metadata: Optional[Dict[str, str]] = Field(default=None, description="User-provided checkpoint metadata")


class SaveWeightsExternalRequest(BaseModel):
    """Request to export model weights in HF format (SDK SaveWeightsExternalRequest)."""

    model_id: str = Field(..., description="Model ID")
    path: str = Field(..., min_length=1, description="Name of the external weights checkpoint")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")
    ttl_seconds: CheckpointTTL = Field(
        default=None,
        description="Checkpoint lifetime in seconds (None = never expires)",
    )
    age_encryption_recipients: Optional[List[str]] = Field(
        default=None, description="age recipients; this server does not encrypt and rejects a non-empty list",
    )
    type: Literal["save_weights_external"] = "save_weights_external"


class SetCheckpointTTLRequest(BaseModel):
    """PUT .../checkpoints/<kind>/<name>/ttl (SDK set_checkpoint_ttl): expire
    ttl_seconds from now, or never when null. Same bounds as save_weights_external."""

    ttl_seconds: CheckpointTTL = Field(
        ...,
        description="Seconds until expiry (null = never expires)",
    )


class LoadWeightsRequest(BaseModel):
    """Request to load model weights, addressed one of two ways (the SDK's own split):
    `model_id` (+ `seq_id`): into a model just created, as its first request;
    `session_id` + `model_seq_id`: create-via-load, the load creates the model
    `{session_id}:train:{model_seq_id}` with the checkpoint's base model and LoRA config."""

    model_id: Optional[str] = Field(default=None, description="Model to load into (legacy addressing)")
    seq_id: SeqId = Field(default=None, description="Sequence ID for ordering")
    session_id: Optional[str] = Field(default=None, description="Create-via-load: the session that owns the new model")
    model_seq_id: SeqId = Field(default=None, description="Create-via-load: the new model's sequence id in its session")
    base_model: Optional[str] = Field(default=None, description="Create-via-load: must be the checkpoint's base model")
    user_metadata: Optional[Dict[str, Any]] = Field(default=None, description="Create-via-load: metadata for the new training run")
    weights_access_token: Optional[str] = Field(default=None, description="Another account's token; no accounts are served")
    path: str = Field(..., description="tinker://<run>/weights/<name> to load from")
    optimizer: bool = Field(default=False, description="Also restore optimizer state (the checkpoint must carry it)")
    optimizer_config: Optional[OptimizerConfig] = Field(default=None, description="Optimizer family of the restored run; must be the model's own")

    def creates(self) -> bool:
        """True for create-via-load addressing. Raises ValueError (a 400) when the
        request mixes the two forms, or names an account token."""
        legacy = self.model_id is not None or self.seq_id is not None
        session = self.session_id is not None or self.model_seq_id is not None
        if legacy == session:
            raise ValueError("load_weights takes either model_id (+ seq_id) or session_id + model_seq_id, not both or neither")
        if session and (self.session_id is None or self.model_seq_id is None):
            raise ValueError("create-via-load needs both session_id and model_seq_id")
        if legacy and self.model_id is None:
            raise ValueError("seq_id without model_id")
        if not session and (self.base_model is not None or self.user_metadata is not None):
            raise ValueError("base_model and user_metadata are create-via-load fields; the model already exists")
        if self.weights_access_token is not None:
            raise ValueError("weights_access_token names another account; this server serves one account")
        return session


class RetrieveFutureRequest(BaseModel):
    """Request to retrieve async operation result."""

    request_id: str = Field(..., description="Request ID to retrieve")
    # SDK >= 0.25 sends this; results are always returned inline, so it is accepted and ignored.
    allow_metadata_only: bool = Field(default=False, description="Accepted for SDK compatibility; no effect")


# The proto wire carries a sampling seed as a uint64, and the engines take no wider range: mlx's mx.random.seed
# refuses a negative seed or one past 2**64 - 1 with TypeError, and torch's Generator.manual_seed one past 2**64 - 1.
SEED_MAX = 2**64 - 1


class SamplingParams(BaseModel):
    """Sampling parameters for text generation."""

    # The defaults are the SDK's (tinker.types.SamplingParams): a body that leaves one out samples as the SDK would.
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=1.0, gt=0.0, le=1.0, description="Top-p (nucleus) sampling")
    top_k: int = Field(default=-1, ge=-1, description="Top-k sampling (-1 for no limit)")
    # Required: the SDK drops a None max_tokens on the wire, and a server default
    # silently truncated every turn to 256; no cap — the model context is the
    # only limit, enforced per request (SampleRequestError) against the engine.
    max_tokens: int = Field(..., ge=1, description="Maximum tokens to generate (required)")
    # The SDK's forms: one string, strings, or token ids. normalize_stop leaves strings here and ids in
    # stop_token_ids.
    stop: Optional[Union[str, TokenIds, List[str]]] = Field(default=None, description="Stop sequences")
    stop_token_ids: Optional[TokenIds] = Field(default=None, description="Stop token IDs")
    # SDK SamplingParams carries seed; without this field pydantic silently
    # drops it and seeded sampling is non-reproducible (found in verl M2 G8)
    seed: Optional[int] = Field(default=None, ge=0, le=SEED_MAX, description="Random seed for reproducible generation")

    @model_validator(mode="after")
    def normalize_stop(self):
        """
        A single string in 'stop' becomes one stop sequence, as the SDK's SamplingParams.stop allows.
        Integers in 'stop' move to 'stop_token_ids': clients pass token IDs in the stop field.
        """
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        elif self.stop and isinstance(self.stop[0], int):
            self.stop_token_ids = (self.stop_token_ids or []) + self.stop
            self.stop = None
        return self


class GetInfoRequest(BaseModel):
    """Request for model information."""

    model_id: str = Field(..., description="Model ID")

class SamplingSessionFuturesTarget(BaseModel):
    """Poll target of /retrieve_futures: one (possibly cloned) sampling session.
    `cloned_sampler_id` is seq_id // 1_000_000_000 (0 for the original client). """
    type: Literal["sampling_session"] = "sampling_session"
    sampling_session_id: str = Field(..., description="Sampling session the samples were submitted under")
    cloned_sampler_id: int = Field(default=0, ge=0, description="seq_id block of the (cloned) SamplingClient")

class SessionFuturesPollRequest(BaseModel):
    """Per session completion poll (SDK type FuturesRetrieveRequest). """
    target: SamplingSessionFuturesTarget
    prev_cursor: int = Field(default=0, ge=0, description="Cursor from the preious response; entries below it are acknowledged")
    timeout: Optional[float] = Field(default=None, ge=0, description="Requested hold in seconds; the server caps it")
    retrieved_request_ids: List[str] = Field(default_factory=list, description="Results the client has fetched; the server frees them")

class CancelFutureRequest(BaseModel):
    """Cancel an in-flight sample the SDK has abandaned."""
    request_id: str = Field(..., description="Sample request to cancel")

# The SDK gives up after 120 minutes without progress; retain finished futures above that window.
MIN_CLEANUP_AGE_HOURS = 3
# Ten years, CheckpointTTL's bound: the cutoff is now minus this many hours, and past about 17 million hours
# that is before year 1, where datetime raises.
MAX_CLEANUP_AGE_HOURS = TEN_YEARS_S // 3600


class CleanupFuturesRequest(BaseModel):
    """Request to clean up futures aged from their last status update."""

    max_age_hours: int = Field(default=24, ge=MIN_CLEANUP_AGE_HOURS, le=MAX_CLEANUP_AGE_HOURS,
                               description="Finished future retention in hours after the last status update")


class TelemetryRequest(BaseModel):
    """Telemetry data submission."""

    event_type: str = Field(..., description="Type of telemetry event")
    data: Dict[str, Any] = Field(default_factory=dict, description="Event data")


# ============= Tensor Data Models =============

class TensorData(BaseModel):
    """Tensor serialization format for Tinker API (`data`, `shape`, `dtype` on the wire).

    `values` holds the flattened values as they arrived: a list from a JSON body, a 1-D numpy array
    from a proto body. Code that builds a tensor reads `values`; `data` is the same values as a list,
    which costs a Python number per value when they arrived as an array.
    `tests/unit/backends/test_converter_wire_parity.py` holds every converter to both arrivals."""

    values: list_or_array(List[Any]) = Field(..., alias="data", description="Tensor data (flattened)")
    shape: Optional[List[int]] = Field(default=None, description="Tensor shape")
    dtype: Optional[str] = Field(default=None, description="Data type")

    @property
    def data(self) -> List[Any]:
        return self.values.tolist() if is_array(self.values) else self.values


# ============= Forward/Forward-Backward Models =============

class LossFnInputs(BaseModel):
    """Base class for loss function inputs."""
    pass


class RLLossFnInputs(LossFnInputs):
    """RL training loss inputs (PPO/GRPO)."""
    target_tokens: TensorData = Field(..., description="Target token IDs")
    logprobs: TensorData = Field(..., description="Old action log probabilities")
    advantages: TensorData = Field(..., description="Advantage estimates")
    mask: Optional[TensorData] = Field(default=None, description="Loss mask")
    ref_logprobs: Optional[TensorData] = Field(default=None, description="Reference logprobs")
    values: Optional[TensorData] = Field(default=None, description="Value estimates")
    returns: Optional[TensorData] = Field(default=None, description="Returns")


class SFTLossFnInputs(LossFnInputs):
    """Supervised fine-tuning loss inputs."""
    target_tokens: Optional[TensorData] = Field(default=None, description="Target token IDs")
    target: Optional[TensorData] = Field(default=None, description="Target tokens (alt format)")
    weights: Optional[TensorData] = Field(default=None, description="Token weights")
    mask: Optional[TensorData] = Field(default=None, description="Loss mask")


class ModelInputChunk(BaseModel):
    """Chunk in model input - text or image."""
    type: str = Field(default="encoded_text", description="Chunk type: encoded_text or image")
    # text fields (used when type == "encoded_text")
    tokens: Optional[TokenIds] = Field(default=None, description="Token IDs")
    # image fields (used when type == "image")
    data: Optional[str] = Field(default=None, description="Base64-encoded image bytes")
    format: Optional[str] = Field(default=None, description="Image format: png/jpeg")
    expected_tokens: Optional[int] = Field(default=None, description="Expected token count")

    @model_validator(mode='after')
    def infer_image_type(self):
        # Defensive: older SDK versions use model_dump(exclude_unset=True) which
        # strips ImageChunk.type (default value never explicitly set). Infer
        # type from presence of image-only fields so server works with either
        # well-behaved or buggy clients.
        if self.data is not None and self.type == "encoded_text":
            self.type = "image"
        return self




class ModelInput(BaseModel):
    """Flexible model input format."""
    chunks: Optional[List[ModelInputChunk]] = Field(default=None, description="Chunked input")
    tokens: Optional[TokenIds] = Field(default=None, description="Direct tokens")
    input_ids: Optional[TokenIds] = Field(default=None, description="Input IDs")

    def iter_text_tokens(self) -> Iterator[int]:
        """Use nonempty chunks first, then explicit tokens, then legacy input_ids.
        Image chunks do not contribute text tokens even if they carry a tokens field."""
        if self.chunks:
            for chunk in self.chunks:
                if chunk.type != "image" and chunk.tokens is not None:
                    yield from chunk.tokens
        elif self.tokens is not None:
            yield from self.tokens
        elif self.input_ids is not None:
            yield from self.input_ids

    def tokens_by_position(self) -> List[Optional[int]]:
        """The token at every position the input takes up; None at each of an image's `expected_tokens`."""
        if not self.chunks:
            return list(self.iter_text_tokens())
        positions: List[Optional[int]] = []
        for chunk in self.chunks:
            positions.extend([None] * (chunk.expected_tokens or 0) if chunk.type == "image" else chunk.tokens or [])
        return positions


class Datum(BaseModel):
    """The wire datum after boundary validation: what every backend converter
    reads. JSON and proto bodies both validate into this shape."""
    model_input: ModelInput = Field(..., description="Input tokens")
    loss_fn_inputs: Dict[str, TensorData] = Field(..., description="Loss function inputs")


def refuse_empty_model_inputs(data: Sequence[Datum]) -> None:
    """Raises ValueError (a 400) naming the first datum whose model_input holds no token, as
    PromptInput.get_tokens refuses a prompt."""
    for i, datum in enumerate(data):
        if next(datum.model_input.iter_text_tokens(), None) is None:
            raise ValueError(f"model_input of datum {i} holds no tokens")


# The loss inputs in which NaN is refused: no loss can guard against it (a clamp keeps NaN, and NaN times
# a zero advantage is NaN). -inf stays a value of `logprobs`: a sampler returns it for a token whose
# logprob was not finite, and the RL losses clamp and count it.
NAN_REFUSED_INPUTS = ("logprobs", "advantages", "weights")
# The loss inputs in which a value whose magnitude is beyond float32 is refused too: the backends read them as
# float32, where such a value is inf (a JSON 1e39 as much as a proto inf). An advantage or a weight
# multiplies its position's term of the loss, so one infinite value makes the loss and every gradient of the pass
# inf or NaN; the pass's future fails, and the gradients it added fail the next optim_step for all the passes
# accumulated with it (verl's engine then zeroes them).
INF_REFUSED_INPUTS = ("advantages", "weights")
# the largest finite float32, from its bit pattern: this module is imported by the gateway, which loads no numpy
# (tests/unit/gateway/test_imports.py)
FLOAT32_MAX = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]


def _beyond_float32(values: Any) -> bool:
    """Whether a value of `values` (a list or an array) is inf, or a finite number too large for float32.
    The list's values are not typed at the boundary: one that is not a number is left to the converter."""
    if is_array(values):
        return bool((abs(values) > FLOAT32_MAX).any())
    return any(isinstance(v, (int, float)) and abs(v) > FLOAT32_MAX for v in values)


def refuse_non_finite_inputs(data: Sequence[Datum]) -> None:
    """Raises ValueError (a 400) naming the first datum and input of NAN_REFUSED_INPUTS that holds NaN, or of
    INF_REFUSED_INPUTS that holds a value beyond float32."""
    for i, datum in enumerate(data):
        for name in NAN_REFUSED_INPUTS:
            if name not in datum.loss_fn_inputs:   # a loss reads some of them
                continue
            values = datum.loss_fn_inputs[name].values
            # NaN is the one value that differs from itself; an array compares elementwise
            if (values != values).any() if is_array(values) else any(v != v for v in values):
                raise ValueError(f"loss_fn_inputs[{name!r}] of datum {i} holds NaN")
            if name in INF_REFUSED_INPUTS and _beyond_float32(values):
                raise ValueError(f"loss_fn_inputs[{name!r}] of datum {i} holds a value that is inf as float32")


def refuse_misshapen_inputs(data: Sequence[Datum]) -> None:
    """Raises ValueError (a 400) naming the first datum and loss input whose stated shape does not hold
    exactly the values it carries. Only verl's converter read the shape and refused a mismatch, in the task;
    nemo_rl's, automodel's and torchtitan's flatten the values and train on them, and check_target_rank reads
    a target's rank from the shape."""
    for i, datum in enumerate(data):
        for name, tensor in datum.loss_fn_inputs.items():
            if tensor.shape is None:   # no shape on the wire: a flat list
                continue
            if any(dim < 0 for dim in tensor.shape):
                raise ValueError(f"loss_fn_inputs[{name!r}] of datum {i}: shape {tensor.shape} has a negative dimension")
            if math.prod(tensor.shape) != len(tensor.values):
                raise ValueError(f"loss_fn_inputs[{name!r}] of datum {i}: shape {tensor.shape} holds "
                                 f"{math.prod(tensor.shape)} values; data carries {len(tensor.values)}")


_NO_BAD_TARGET: object = object()


def _not_a_token_id(values: Any) -> Any:
    """The first value of `values` (a list or an array) that is not a token id, an int at or above 0, else
    `_NO_BAD_TARGET`. A list's values are not typed at the boundary, so `True`, `"7"`, `7.0` and `None` reach
    here; an array's dtype is the proto tensor's, so one that is not an integer dtype holds no token id."""
    if is_array(values):
        if values.dtype.kind not in "iu":
            return f"a {values.dtype} tensor"
        negative = values[values < 0]
        return int(negative[0]) if negative.size else _NO_BAD_TARGET
    return next((v for v in values if type(v) is not int or v < 0), _NO_BAD_TARGET)


def refuse_non_token_targets(data: Sequence[Datum]) -> None:
    """Raises ValueError (a 400) naming the first datum whose `target_tokens` holds a value that is not a token id.
    torchtitan's converter and the mlx backend checked them against their vocabularies, in the task; verl's and
    automodel's converters read them with torch.long, which takes 2.5 as token 2 and leaves -4 to index outside
    the logits."""
    for i, datum in enumerate(data):
        target = datum.loss_fn_inputs.get("target_tokens")   # RL datums may carry none
        if target is None:
            continue
        bad = _not_a_token_id(target.values)
        if bad is not _NO_BAD_TARGET:
            raise ValueError(f"loss_fn_inputs['target_tokens'] of datum {i} holds {bad!r}, not a token id (an int >= 0)")


def target_not_in_input(datum: Datum, weighed_by: str) -> Optional[Tuple[int, int, int]]:
    """(position, target sent, the input's next token) of the first of `datum`'s rank-1 `target_tokens` that differs
    from the token following it in model_input at a position that counts, else None.

    A position counts where loss input `weighed_by` is not 0, and everywhere when it was not sent: the cookbook's
    rl_loop pads the prompt's targets with 0 under an advantage of 0. The last target follows the input's end, and
    an image has no token to compare with. Inputs of different lengths are compared from the end, as nemo_rl's
    converter aligns them."""
    sent = datum.loss_fn_inputs["target_tokens"].data
    following = [*datum.model_input.tokens_by_position()[1:], *sent[-1:]]
    if sent == following:   # what every shifted datum holds
        return None
    weight = datum.loss_fn_inputs.get(weighed_by)
    counts = [1.0] * len(sent) if weight is None else weight.data
    differing = [(len(sent) - back, target, token) for back, (target, token, count)
                 in enumerate(zip(reversed(sent), reversed(following), reversed(counts)), start=1)
                 if count and token is not None and target != token]
    return differing[-1] if differing else None


class ForwardDatum(Datum):
    """Single forward data sample."""


class ForwardInput(BaseModel):
    """Batch of forward data."""
    data: List[ForwardDatum] = Field(..., description="Batch data")
    loss_fn: str = Field(default="cross_entropy", description="Loss function")
    loss_fn_config: Optional[LossFnConfig] = Field(default=None, description="Loss hyperparameters (see core.loss_registry)")


class ForwardBackwardDatum(Datum):
    """Single forward_backward data sample."""


class ForwardBackwardInput(BaseModel):
    """Batch of forward_backward data."""
    data: List[ForwardBackwardDatum] = Field(..., description="Batch data")
    loss_fn: str = Field(default="cross_entropy", description="Loss function name (see core.loss_registry)")
    loss_fn_config: Optional[LossFnConfig] = Field(default=None, description="Loss hyperparameters (see core.loss_registry)")


# ============= Sampling Models =============

class PromptChunk(BaseModel):
    """Chunk in prompt."""
    tokens: TokenIds = Field(..., description="Token IDs")
    type: str = Field(default="encoded_text", description="Chunk type")


class PromptInput(BaseModel):
    """Flexible prompt format."""
    chunks: Optional[List[PromptChunk]] = Field(default=None, description="Chunked format")
    tokens: Optional[TokenIds] = Field(default=None, description="Direct tokens")
    input_ids: Optional[TokenIds] = Field(default=None, description="Input IDs")

    def get_tokens(self) -> List[int]:
        """Extract tokens from whichever format was provided. Raises ValueError when
        that format holds no tokens, including chunks that are all empty (the SDK's
        ModelInput.from_ints([]))."""
        if self.chunks:
            tokens = [token for chunk in self.chunks for token in chunk.tokens]
        else:
            tokens = self.tokens or self.input_ids or []
        if not tokens:
            raise ValueError("No tokens found in prompt")
        return tokens


# ============= Other Requests =============

class SaveWeightsForSamplerRequest(BaseModel):
    """Save weights for sampler request."""
    model_id: str = Field(..., description="Model ID")
    name: Optional[str] = Field(default=None, description="Checkpoint name (deprecated, use path)")
    path: Optional[str] = Field(default=None, description="Checkpoint path/name")
    seq_id: SeqId = Field(default=None, description="Sequence ID for ordering")
    sampling_session_seq_id: Optional[int] = Field(default=None, description="Sampling session sequence ID for ephemeral saves")
    # the SDK (>= 0.38) always sends it; "snapshot" is its default (types/sampling_client_kind.py)
    kind: Literal["snapshot", "inflight"] = Field(default="snapshot", description="snapshot: fixed weights; inflight: the model's shared, moving weights")
    ttl_seconds: CheckpointTTL = Field(
        default=None,
        description="Checkpoint lifetime in seconds (None = never expires)",
    )
    user_metadata: Optional[Dict[str, str]] = Field(default=None, description="User-provided checkpoint metadata")

    @property
    def ephemeral(self) -> bool:
        """The save names no checkpoint: it only gives a sampling session the weights the engine already holds."""
        return self.sampling_session_seq_id is not None and self.path is None and self.name is None


# ============= Updated Request Models (New Format) =============

class ForwardRequest(BaseModel):
    """Forward pass request (new format)."""
    model_id: str = Field(..., description="Model ID")
    forward_input: ForwardInput = Field(..., description="Forward pass data")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")


class ForwardBackwardRequest(BaseModel):
    """Forward-backward pass request (supports both old and new formats)."""
    model_id: str = Field(..., description="Model ID")
    forward_backward_input: Optional[ForwardBackwardInput] = Field(default=None, description="Training data (new format)")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")
    # Old format fields (for backward compatibility with HTTP tests)
    data: Optional[List[ForwardBackwardDatum]] = Field(default=None, description="Training data (old format)")
    loss_fn: Optional[str] = Field(default=None, description="Loss function (old format)")

    @model_validator(mode='before')
    @classmethod
    def wrap_old_format(cls, values):
        """Convert old format to new format for backward compatibility."""
        if isinstance(values, dict) and 'data' in values and 'forward_backward_input' not in values:
            # flat {data, loss_fn} form -> nested forward_backward_input, in a new dict: the caller's stays as sent
            values = {k: v for k, v in values.items() if k not in ('data', 'loss_fn')} | {
                'forward_backward_input': {'data': values['data'], 'loss_fn': values.get('loss_fn', 'cross_entropy')}}
        return values

    @validator('forward_backward_input', always=True)
    @classmethod
    def ensure_forward_backward_input(cls, v):
        """Ensure forward_backward_input is set."""
        if v is None:
            raise ValueError("Either 'forward_backward_input' or 'data' must be provided")
        return v


class AdamParams(BaseModel):
    """One AdamW step's hyperparameters (SDK `AdamParams`, sent as `adam_params`).

    The bounds are the ones torch.optim.AdamW's constructor checks. They are checked here because a backend
    writes each step's values into its live optimizer's param_groups (automodel's worker optim_step), which
    the constructor's checks never see. A value that is not finite is refused (allow_inf_nan=False, as on
    DimuonParams).

    eps is the one bound stricter than the constructor's, which takes 0. A fresh LoRA has B = 0, so A's gradient
    is exactly 0 on the first step, and with eps = 0 the update m / (sqrt(v) + eps) is 0/0: a NaN is written into
    A, and the gradient-norm guard does not see it, the norm being a finite 0. Derived from the update rule, not run."""
    model_config = ConfigDict(allow_inf_nan=False)

    type: Literal["adamw"] = "adamw"   # the SDK's adam_params carry no type: the field names the family
    learning_rate: float = Field(default=0.0001, ge=0, description="Learning rate")
    beta1: float = Field(default=0.9, ge=0, lt=1, description="Beta1 coefficient")
    beta2: float = Field(default=0.95, ge=0, lt=1, description="Beta2 coefficient")
    eps: float = Field(default=1e-12, gt=0, description="Epsilon for numerical stability")
    weight_decay: float = Field(default=0.0, ge=0, description="Weight decay")
    # the SDK defines 0 (no clipping) and positive norms; a negative one is a caller bug
    grad_clip_norm: float = Field(default=0.0, ge=0, description="Gradient clip norm (0.0 = no clipping)")


class DimuonParams(BaseModel):
    """One Dimuon step's hyperparameters (SDK `DimuonParams`, sent as
    `optimizer_params`); the constraints are the SDK's."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["dimuon"] = "dimuon"   # the SDK's own default: one value, the family's name
    learning_rate: float = Field(..., ge=0, description="Step size")
    beta1: float = Field(default=0.9, ge=0, lt=1, description="Momentum EMA coefficient")
    grad_clip_norm: float = Field(default=0.0, description="Max global grad norm; a nonpositive value disables clipping")


OptimParams = Union[AdamParams, DimuonParams]


class OptimStepRequest(BaseModel):
    """Request to perform optimizer step (new format)."""
    model_id: str = Field(..., description="Model ID")
    adam_params: Optional[AdamParams] = Field(default=None, description="AdamW step parameters (SDK AdamParams)")
    optimizer_params: Optional[Dict[str, Any]] = Field(
        default=None, description="Another family's step parameters, named by `type` (SDK DimuonParams)")
    step_num: Optional[int] = Field(default=None, ge=0, description="Step number for logging")
    seq_id: SeqId = Field(default=None, description="Per-model sequence number (idempotent retries)")

    def optim_params(self) -> OptimParams:
        """The one family's parameters this step carries. Raises ValueError (a
        400): both keys or neither, a family optimizer_params cannot name, or a
        DimuonParams field outside its constraints. AdamParams' own constraints
        are checked where the body is parsed: a 422 that never reaches here."""
        if (self.adam_params is None) == (self.optimizer_params is None):
            raise ValueError("optim_step takes exactly one of adam_params (adamw) and optimizer_params (dimuon)")
        if self.adam_params is not None:
            return self.adam_params
        assert self.optimizer_params is not None
        if "type" not in self.optimizer_params:
            raise ValueError("optimizer_params names no type")
        family = self.optimizer_params["type"]
        if family != "dimuon":
            raise ValueError(f"optimizer_params.type {family!r} is not a family optimizer_params carries; "
                             "'dimuon' is (adamw goes as adam_params)")
        try:
            return DimuonParams.model_validate(self.optimizer_params)
        except ValidationError as e:
            fields = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors())
            raise ValueError(f"optimizer_params (dimuon): {fields}") from e


class ASampleRequest(BaseModel):
    """Async sampling request (new format)."""
    num_samples: int = Field(default=1, ge=1, le=100, description="Number of samples")
    prompt: PromptInput = Field(..., description="Input prompt")
    sampling_params: Optional[SamplingParams] = Field(default=None, description="Sampling parameters")
    base_model: Optional[str] = Field(default=None, description="Base model")
    model_path: Optional[str] = Field(default=None, description="Model path")
    sampling_session_id: Optional[str] = Field(default=None, description="Sampling session ID (alternative to base_model/model_path)")
    seq_id: Optional[int] = Field(default=None, description="Sequence ID within sampling session")
    prompt_logprobs: bool = Field(default=False, description="Return prompt logprobs")
    topk_prompt_logprobs: int = Field(default=0, ge=0, description="Top-k prompt logprobs to return")
    topk_sample_logprobs: int = Field(default=0, ge=0, description="Top-k logprobs per sampled token")
    # Score only the last N prompt tokens; earlier prompt_logprobs / top-k rows
    # are None. Requires prompt_logprobs and 1 <= N <= len(prompt) - 1 (router).
    prompt_logprobs_last_n: Optional[int] = Field(default=None, description="Score only the last N prompt tokens")
    # SDK 0.33 fields this server does not serve; accepted so the router can
    # refuse them by name (400) instead of pydantic silently dropping them.
    target_prompt_logprobs: Optional[TensorData] = Field(default=None, description="Unsupported: token ids to score")
    prompt_alt_tokens_k: int = Field(default=0, ge=0, description="Unsupported: alternative prompt draws")
    record_stability_info: Optional[bool] = Field(default=None, description="Unsupported when true: StableReinforce records")


class SampleRequest(BaseModel):
    """Sync sampling request (new format)."""
    prompts: List[TokenIds] = Field(..., description="List of tokenized prompts")
    num_samples: int = Field(default=1, ge=1, le=100, description="Number of samples")
    sampling_params: Optional[SamplingParams] = Field(default=None, description="Sampling parameters")
    base_model: Optional[str] = Field(default=None, description="Base model")
    model_path: Optional[str] = Field(default=None, description="Model path")
    sampling_session_id: Optional[str] = Field(default=None, description="Sampling session ID (alternative to base_model/model_path)")
    seq_id: Optional[int] = Field(default=None, description="Sequence ID within sampling session")


class CreateSamplingClientRequest(BaseModel):
    """Create sampling client request (new format)."""
    sampling_session_id: Optional[str] = Field(default=None, description="A sampler the gateway holds; its model arrives in the headers")
    model_path: Optional[str] = Field(default=None, description="Tinker URI path")
    base_model: Optional[str] = Field(default=None, description="HuggingFace model path")
    sampling_params: Optional[SamplingParams] = Field(default=None, description="Default sampling parameters")


# ============= Session Models =============

class CreateSessionRequest(BaseModel):
    """Request to create a new client session."""
    tags: List[str] = Field(default_factory=list, description="Session tags")
    user_metadata: Optional[Dict[str, Any]] = Field(default=None, description="Custom metadata")
    sdk_version: str = Field(default="unknown", description="SDK version")
    display_name: Optional[str] = Field(default=None, description="Non-unique name for display and search")
    project_id: Optional[str] = Field(default=None, description="The server's one project, or None")
    type: str = Field(default="create_session", description="Request type")


# Session search (SDK >= 0.38 types/session_search_request.py): the server mirrors the SDK's
# defaults and bounds. One implicit owner and project: this server has no accounts.
LOCAL_OWNER = "urn:tinkercloud:owner:local"
DEFAULT_PROJECT = "default"


# The largest page the offset-paged list routes (training runs, checkpoints, sessions) return: the
# SDK CLI's `checkpoint list` asks for pages of 1000 (tinker cli/commands/checkpoint.py).
MAX_PAGE_LIMIT = 1000


class UnknownProject(ValueError):
    """A project id other than the one this server has (a 404, as Tinker answers an unknown project)."""


def require_known_projects(project_ids: Iterable[str]) -> None:
    """Raise UnknownProject unless every id is DEFAULT_PROJECT."""
    unknown = [p for p in project_ids if p != DEFAULT_PROJECT]
    if unknown:
        raise UnknownProject(f"project {', '.join(unknown)} not found; this server has one project, {DEFAULT_PROJECT!r} "
                             "(the SDK takes project_id from TINKER_PROJECT_ID)")


class SessionStatusQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["active", "cancelled", "failed", "client_finished"]
    reasons: Optional[List[Literal["success", "errored", "interrupted"]]] = Field(default=None, min_length=1)


class SearchOwner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["own", "accessible", "user"] = "own"   # the SDK's default owner (types/search_owner.py)
    owner_urns: Optional[List[str]] = Field(default=None, min_length=1, max_length=10)

    @model_validator(mode="after")
    def _urns_with_user(self) -> "SearchOwner":
        if (self.type == "user") != (self.owner_urns is not None):
            raise ValueError("owner_urns is given exactly when owner type is 'user'")
        return self


def owner_is_local(owner: SearchOwner) -> bool:
    """Whether a search by `owner` can match anything here: this server has one owner, LOCAL_OWNER. A search for
    other users' records (type "user" without it) matches none. "own" and "accessible" reach the local owner."""
    if owner.type != "user":
        return True
    assert owner.owner_urns is not None  # SearchOwner pairs the fields
    return LOCAL_OWNER in owner.owner_urns


class SessionSearchCursor(BaseModel):
    last_created_at: AwareDatetime
    last_session_id: str


class SessionSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: Optional[str] = None
    project_ids: Optional[List[str]] = None
    user_metadata: Dict[str, str] = Field(default_factory=dict)
    display_name: Optional[str] = Field(default=None, min_length=1)
    owner: SearchOwner = Field(default_factory=SearchOwner)
    statuses: Optional[List[SessionStatusQuery]] = Field(default=None, min_length=1)
    limit: int = Field(default=50, ge=1, le=200)
    cursor: Optional[SessionSearchCursor] = None


class CheckpointSearchCursor(BaseModel):
    last_created_at: AwareDatetime
    last_checkpoint_uuid: str


class CheckpointSearchRequest(BaseModel):
    """SDK checkpoint search: every metadata pair exact, type exact and base models any-of."""
    model_config = ConfigDict(extra="forbid")
    project_ids: Optional[List[str]] = None
    user_metadata: Dict[str, str] = Field(default_factory=dict)
    checkpoint_type: Optional[CheckpointType] = None
    owner: SearchOwner = Field(default_factory=SearchOwner)
    base_models: Optional[List[str]] = None
    limit: int = Field(default=50, ge=1, le=200)
    cursor: Optional[CheckpointSearchCursor] = None


class SessionHeartbeatRequest(BaseModel):
    """Request to send session heartbeat."""
    session_id: str = Field(..., description="Session ID to heartbeat")
    type: str = Field(default="session_heartbeat", description="Request type")


class ResolveSamplerTargetRequest(BaseModel):
    """The gateway asks the engine which model a sampler's path names (create_sampling_session)."""
    model_path: Optional[str] = Field(default=None, description="Tinker path to model weights")
    base_model: Optional[str] = Field(default=None, description="Base model for sampling")


class CreateSamplingSessionRequest(BaseModel):
    """Request to create a sampling session."""
    session_id: str = Field(..., description="Parent session ID")
    sampling_session_seq_id: int = Field(..., description="Sequence ID within session")
    base_model: Optional[str] = Field(default=None, description="Base model for sampling")
    model_path: Optional[str] = Field(default=None, description="Tinker path to model weights")
    type: str = Field(default="create_sampling_session", description="Request type")


class JoinSamplingSessionRequest(BaseModel):
    """Request from a cloned SamplingClient for its own client id."""
    sampling_session_id: str = Field(..., description="Existing sampling session to join")
    type: str = Field(default="join_sampling_session", description="Request type")


class FinishReason(BaseModel):
    """Why the client finished its session."""
    type: Literal["success", "errored", "interrupted"] = Field(..., description="Terminal outcome")


class FinishSessionRequest(BaseModel):
    """Request to mark a session terminal (POST /api/v1/sessions/{id}/finish)."""
    reason: FinishReason = Field(..., description="Terminal outcome; first-wins")
    detail: Optional[str] = Field(default=None, description="Human-readable explanation")


# ============= Weights Info Models =============

class WeightsInfoRequest(BaseModel):
    """Request to get weights/checkpoint info from tinker path."""
    tinker_path: str = Field(..., description="Tinker URI path (e.g. tinker://model_xxx/weights/checkpoint_name)")
