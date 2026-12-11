"""
Abstract base classes for the backend abstraction layer.

Defines TrainingBackend, ArgumentBuilder, DataConverter, BackendHandle,
and BackendError — the contracts that Miles and NeMo RL implementations
must satisfy.
"""
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Generic, List, Optional, Tuple, TypeVar

from ..models.requests import Datum, OptimParams
from ..env_config import EnvConfig


class BackendError(Exception):
    """Common error type for all backend operations."""

    def __init__(
        self,
        message: str,
        backend: str,
        operation: str,
        original_error: Optional[Exception] = None,
    ):
        self.backend = backend
        self.operation = operation
        self.original_error = original_error
        detail = f"[{backend}] {operation}: {message}"
        if original_error:
            detail += f" (caused by {type(original_error).__name__}: {original_error})"
        super().__init__(detail)


class ModelFailed(BackendError):
    """The model's state is no longer known good and the backend released its workers. The handle
    carries the reason (`BackendHandle.failure`) from here on: the model can only be deleted, and
    the service answers its other requests with that reason (core/model_state.py)."""


@dataclass
class BackendHandle:
    """Opaque handle to backend-specific runtime state."""

    model_id: str
    backend_type: str  # "miles" | "nemo_rl"
    # Inference-engine context window in tokens: a sample() must satisfy
    # len(prompt) + max_tokens <= context_length. Each backend fills it at
    # create_model from the number its engine was actually booted with; None
    # means unknown and the service skips the check.
    context_length: Optional[int] = None
    # Largest top-k the inference engine computes per position
    # (topk_sample_logprobs / topk_prompt_logprobs); None means unknown and
    # the service skips the check.
    max_topk_logprobs: Optional[int] = None
    # Optimizer steps applied since create; pins samplers and checkpoint records.
    weight_version: int = 0
    # HF model directory the engine loaded (tokenizer source for get_tokenizer_info);
    # empty for backends that resolve no HF checkpoint.
    hf_path: str = ""
    # Base URLs of the HTTP servers this model is served from, as booted (one
    # behind a router, or one per data-parallel leader); empty for in-process
    # engines. The model service publishes them to core.routing at
    # create_model; sample paths read the table, not this.
    inference_endpoints: Tuple[str, ...] = ()
    # The head the model's config.json declared at create (objectives.py);
    # language modeling unless a classification backend read one.
    objective: str = "language_modeling"
    num_labels: Optional[int] = None
    # Why the model failed, set by the backend before it raises ModelFailed; None while the model's
    # state is known good. The service reads it to answer the model's requests (core/model_state.py).
    failure: Optional[str] = None


# Each backend's handle subclass: a backend only ever receives the handles its
# own create_model returned, so its methods are typed on that subclass.
H = TypeVar("H", bound=BackendHandle)


class TrainingBackend(ABC, Generic[H]):
    """
    Contract for post-training backends.

    TinkerCloud services call these methods; backend implementations
    translate to Miles or NeMo RL native APIs.
    """

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        # The factory's constructor contract; backends keep their own __init__.
        self.overrides = overrides or {}

    # False for in-process backends (no Ray actors); the server then skips ray.init.
    needs_ray: bool = True
    # False for a backend that runs no GPU work (the fake one): ModelService then skips GPU detection at create and
    # passes num_gpus=0 (an explicit parallelism num_gpus still wins). Every real backend keeps True, and a create
    # on a machine with no GPU source is refused for it.
    needs_gpus: bool = True
    # The backend's declared env knobs (logged at startup); None: it has none.
    config: Optional[EnvConfig] = None
    # Loss names (core.loss_registry) this backend can train; TrainingService
    # rejects others with UnsupportedFeatureError before any GPU work.
    SUPPORTED_LOSS_FNS: FrozenSet[str] = frozenset()
    # Optimizer families (models.requests.OPTIMIZER_FAMILIES) this backend
    # serves; ModelService refuses a create or load naming another with 400
    # before the backend sees it.
    SUPPORTED_OPTIMIZERS: FrozenSet[str] = frozenset()
    # Sampler kinds (SaveWeightsForSamplerRequest.kind) this backend serves. "inflight"
    # needs a backend whose sampler serves the model's newest published weights.
    SUPPORTED_SAMPLER_KINDS: FrozenSet[str] = frozenset({"snapshot"})
    # Loss functions under which this backend reads `target_tokens` of shape [N, K]
    # (K candidates per position, weights of the same shape). Under any other loss it
    # reads one target per position; the router refuses the rest before a pass is queued.
    NK_TARGET_LOSS_FNS: FrozenSet[str] = frozenset()
    # Estimated request bytes at which the SDK closes a forward or forward_backward chunk
    # (ClientConfigResponse.fwdbwd_max_chunk_bytes_count). Each chunk is a pass of its own, so a
    # backend whose pass has a cost that does not shrink with the pass declares more.
    # 5,000,000 is the SDK's own default.
    FWDBWD_MAX_CHUNK_BYTES: int = 5_000_000
    # True when the backend serves a base-model sampler (create_sampling_client(base_model=...)):
    # sample() on base_model_handle() draws from the base model with no adapter. Other
    # backends refuse it with 400 before any of the two methods below is called.
    serves_base_model_sampling: bool = False

    def model_repositories(self, base_model: str) -> List[str]:
        """The model repositories, hub ids or local directories, this backend loads for `base_model`,
        exactly as it resolves them; [] for a backend that loads no model. The server checks each for
        code it declares before the backend sees the model (utils.model_config.check_model_code)."""
        return [base_model]

    async def check_base_model(self, base_model: str) -> None:
        """Raises ValueError naming `base_model` when this backend cannot serve it as a
        base-model sampler. Cheap: no engine starts here."""
        raise NotImplementedError(f"{type(self).__name__} serves no base-model sampler")

    async def base_model_handle(self, base_model: str) -> H:
        """The handle sample() takes for a base-model sampler of `base_model` (one that
        check_base_model accepted), starting its inference engine on first use."""
        raise NotImplementedError(f"{type(self).__name__} serves no base-model sampler")

    @abstractmethod
    async def create_model(
        self,
        model_id: str,
        request_id: str,
        base_model: str,
        num_gpus: int,
        lora_config: Optional[Dict[str, Any]] = None,
        parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None,
        rollout_config: Optional[Dict[str, Any]] = None,
        native_root: Optional[Path] = None,
        *,
        optimizer: str,
    ) -> H:
        """
        Initialize training actors and inference engine.

        `optimizer` is the model's family for life, one of this backend's
        SUPPORTED_OPTIMIZERS (the service checked).

        Everything a backend sizes itself by comes from its own configuration
        or the model's config.json, never from the request (specs/025, D17):
        context length, batch shape, debug mode, staleness bound. Weights
        arrive through load_checkpoint (D9); nothing is loaded at create.
        `native_root` is this model's private directory under the checkpoint
        base -- the place for anything the engine writes on its own terms
        (Megatron --save, per-adapter step checkpoints); the service always
        passes it, and it outlives the model so a later resume can find what
        was written there.

        The backend reads the model's raw config.json itself
        (utils.model_config.read_raw_hf_config): context length for its own
        sizing, and the classification head via objectives.classification_spec.
        Language-modeling backends (Miles, NeMo RL, verl) must reject a model
        that declares a head with BackendError; the classification backend
        (Megatron-Bridge) requires one. The fake backend reads
        nothing: it is a test double.

        Returns:
            BackendHandle with backend-specific state.

        Raises:
            BackendError: If actors fail to initialize.
        """
        ...

    @abstractmethod
    async def forward(
        self,
        handle: H,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Forward-only pass (no gradient computation).

        Returns:
            {"loss_fn_outputs": [...], "metrics": {...}}
        """
        ...

    @abstractmethod
    async def forward_backward(
        self,
        handle: H,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Accumulate gradients for the given data.

        `loss_fn_config` carries the per-call hyperparameters validated by
        core.loss_registry (e.g. PPO clip thresholds); a backend that cannot
        honour a given value must raise UnsupportedFeatureError, never ignore it.

        Multiple forward_backward calls accumulate gradients before
        a single apply_optimizer_step call.

        Backend behavior:
        - Miles: Executes forward+backward immediately. Returns real
          loss, logprobs, and metrics. deferred=False.
        - NeMo RL: Buffers data (no GPU work). Returns deferred result.
          Real training happens at apply_optimizer_step().

        Deferred result contract (NeMo RL):
            When deferred=True, the response contains:
            - "metrics": {} (empty dict — no training has occurred)
            - "loss_fn_outputs": [] (empty list — logprobs not yet computed)
            - "deferred": True
            The EMPTY loss_fn_outputs list is the deferred signal as seen by
            clients — the "deferred" flag itself does not cross the wire, so
            a backend must not return placeholder logprobs when deferring.
            Real metrics and logprobs are returned by apply_optimizer_step()
            as a single batch covering all buffered forward_backward calls
            (the aggregate loss arrives as metrics["total_loss"] there, which
            clients prefer when fb returned no logprobs).

        Logprobs resolution (CHK011):
            NeMo RL computes training logprobs at optim_step time, not
            per forward_backward call. Clients that need per-minibatch
            logprobs (e.g., tinker-cookbook compute_kl_sample_train) should
            use get_logprobs() for a separate forward-only pass, or accept
            batch-level logprobs from apply_optimizer_step().

        Returns:
            {
                "loss_fn_outputs": [...],
                "metrics": {...},
                "deferred": bool,  # True if metrics are estimated
            }
        """
        ...

    @abstractmethod
    async def apply_optimizer_step(
        self,
        handle: H,
        optim_params: OptimParams,
    ) -> Dict[str, Any]:
        """
        Apply accumulated gradients via optimizer step, then sync
        weights to inference engine.

        optim_params: the request's AdamParams or DimuonParams, its family
        already checked against the model's by the service; the learning rate
        is read from it. The wire always carries one (OptimStepRequest refuses
        a step without). Per-step fields a path cannot apply:
        nemo_rl and verl warn (betas, eps, clip); miles applies the learning
        rate only; megatron_bridge's worker steps at its scheduler's rate and
        reports the request's rate only when its optimizer has no param_groups.

        NeMo RL behavior:
            Concatenates all buffered forward_backward data and calls
            policy.train() once. NeMo RL internally micro-batches the
            concatenated data according to train_micro_batch_size.

        Ordering guarantees (CHK019):
            Buffered microbatches are concatenated in FIFO order (order
            of forward_backward calls). However, NeMo RL may internally
            process micro-batches in any order. For GRPO training, micro-
            batch ordering does not affect correctness — each sample's
            advantage is pre-computed and independent.

        Buffer-to-batch-size relationship (CHK027):
            NeMo RL processes ALL provided data regardless of
            train_global_batch_size config. If 4 forward_backward calls
            buffer 1024 samples each (4096 total) but train_global_batch_size
            is 2048, NeMo RL processes all 4096 samples using micro-batching.
            Ensure train_global_batch_size matches expected total buffered
            samples to avoid unexpected gradient accumulation behavior.

        Failure recovery (CHK024):
            The buffer is cleared BEFORE policy.train() executes. If
            policy.train() fails (e.g., OOM), buffered data is lost.
            The client must re-send all forward_backward() data and retry.
            There is no automatic retry mechanism.

        Returns:
            {"success": bool, "grad_norm": float, "metrics": {...}}

            Client-visibility rule: any value SDK clients must see goes in
            "metrics" — the SDK's response models follow the upstream tinker
            shapes and silently drop unknown TOP-LEVEL fields (top level
            reaches raw-HTTP callers only). The service layer mirrors
            grad_norm into metrics; a backend adding a new client-facing
            value must put it in metrics itself.
        """
        ...

    @abstractmethod
    async def update_inference_weights(
        self,
        handle: H,
    ) -> None:
        """Sync training weights to inference engine without optimizer step."""
        ...

    @abstractmethod
    async def save_checkpoint(
        self,
        handle: H,
        root: Path,
        step: Optional[int] = None,
        persist: bool = True,
    ) -> None:
        """
        Write a checkpoint under `root` (an existing, empty directory the store
        created). What goes inside is the backend's: its native format wherever
        the engine can write one, optimizer state wherever it can be restored,
        and the cross-backend interchange adapter (training/checkpoints/
        interchange.py) so another engine can import it. `step` is the store's
        per-model counter for this save, held by no other checkpoint the store
        records -- the label for counter-named native artifacts (Megatron
        iter_*; CheckpointStore.next_step says which values return). It is
        None, and `persist` False, for an ephemeral sampler save: the weights
        already reached the inference engine and nothing need be written.

        Raises:
            BackendError: If the checkpoint cannot be written; the store then
                marks the save failed and nothing under `root` is trusted.
        """
        ...

    @abstractmethod
    async def load_checkpoint(
        self,
        handle: H,
        root: Path,
        optimizer: bool = False,
    ) -> None:
        """
        Load the checkpoint under `root` (a completed `weights` checkpoint, as
        resolved by the store) into a live model.

        `optimizer=False` restores weights only and leaves the model's optimizer
        state as it is (fresh on a model that has not trained). `optimizer=True`
        also restores the optimizer state the checkpoint carries, and MUST raise
        BackendError when the checkpoint has none or the backend cannot restore
        it: never a silent partial resume. create_model(checkpoint_path=...) is
        the weights-only load; save_checkpoint writes optimizer state wherever
        the backend can.

        After loading, syncs weights to the inference engine via
        update_inference_weights / refit_policy_generation.

        Args:
            handle: Backend handle returned by create_model.
            root: The checkpoint directory.
            optimizer: Also restore optimizer state.

        Raises:
            BackendError: If checkpoint loading fails, or optimizer state was
                requested and is unavailable.
        """
        ...

    async def export_external_weights(self, handle: H, root: Path, step: Optional[int]) -> None:
        """Write the model's weights under `root` in HuggingFace format, one
        file per download (save_weights_external). Default: a native save into
        a scratch dir under `root`, then the interchange adapter it published
        is moved to the top of `root` and the scratch dir removed. That covers
        LoRA on every backend that writes the interchange adapter; a full
        fine-tune, or a save before the first optimizer step, publishes no
        adapter and raises BackendError (never an empty export). A backend
        with a real HF export for full weights overrides this.

        Raises:
            BackendError: nothing exportable, or the native save failed.
        """
        from ..checkpoints.interchange import find_hf_adapter

        scratch = root / ".native"
        scratch.mkdir()
        await self.save_checkpoint(handle, scratch, step=step, persist=True)
        adapter = find_hf_adapter(str(scratch))
        if adapter is None:
            shutil.rmtree(scratch, ignore_errors=True)
            raise BackendError(
                "no HF export: the backend publishes HF weights for LoRA adapters only, and this "
                "save produced none (full fine-tune, or no optimizer step taken yet)",
                backend=handle.backend_type, operation="export_external_weights",
            )
        for entry in Path(adapter).iterdir():
            shutil.move(str(entry), str(root / entry.name))
        shutil.rmtree(scratch)

    async def close(self) -> None:
        """Release process-level resources the backend holds (HTTP connection
        pools, clients to its engines). Called once at server shutdown, after
        every model has been deleted. Default: nothing to release."""
        return None

    @abstractmethod
    async def delete_model(
        self,
        handle: H,
    ) -> None:
        """Release all GPU resources and Ray actors."""
        ...

    @abstractmethod
    async def get_logprobs(
        self,
        handle: H,
        data: List[Datum],
    ) -> List[Any]:
        """
        Compute log probabilities for given data using training model.

        Returns:
            List of per-sample logprob tensors.
        """
        ...

    @abstractmethod
    async def sample(
        self,
        handle: H,
        request_id: str,
        prompt_tokens: List[int],
        num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None,
        prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None,
        topk_sample_logprobs: int = 0,
        topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        """
        Generate num_samples completions for one prompt via the backend's
        inference engine.

        Backend behavior:
        - Miles: per-sample HTTP calls to the SGLang router.
        - NeMo RL: one HTTP request per call to a vLLM worker (specs/019).

        `topk_sample_logprobs` / `topk_prompt_logprobs` = k > 0 ask for the k
        most likely tokens at every sampled / prompt position; a backend that
        cannot serve them raises SampleRequestError. `prompt_logprobs_last_n`
        is applied by the service, not here.

        Returns:
            {
                "sequences": [
                    {"tokens": [...], "logprobs": [...],
                     "text": Optional[str], "stop_reason": "stop" | "length",
                     "topk_sample_logprobs": [[(token_id, logprob), ...], ...]  # when k > 0
                    },
                    ...
                ],
                "prompt_logprobs": Optional[List],  # [None, lp1, ...] when requested
                "topk_prompt_logprobs": Optional[List],  # [None, [(token_id, logprob), ...], ...] when k > 0
            }

        Raises:
            BackendError: If the inference engine is unavailable.
        """
        ...

    @abstractmethod
    async def prepare_for_generation(
        self,
        handle: H,
    ) -> None:
        """
        Ensure the inference engine is ready to serve sampling requests.

        Backend behavior:
        - Miles: validates the SGLang router is available (no state change).
        - NeMo RL: safety-net refit + wake if the engine was left in
          training state (fast no-op when already generation-ready).

        Raises:
            BackendError: If the engine cannot be made ready.
        """
        ...


class SampleRequestError(BackendError):
    """A sample() request the engine cannot honor as stated (missing max_tokens,
    prompt + max_tokens past the context window). Terminal: the future fails
    with this message and the client sees HTTP 400, never an engine crash."""

    def __init__(self, message: str, backend: str):
        super().__init__(message, backend=backend, operation="sample")


def wire_shape(tensor) -> List[int]:
    """A wire tensor's shape; a tensor sent without one is a flat list."""
    return list(tensor.shape) if tensor.shape is not None else [len(tensor.values)]


class UnsupportedFeatureError(BackendError):
    """Raised when a backend-specific feature is requested on the wrong backend."""

    def __init__(self, feature: str, backend: str, suggestion: str = ""):
        msg = f"Feature {feature!r} is not supported on the {backend} backend"
        if suggestion:
            msg += f". {suggestion}"
        super().__init__(msg, backend=backend, operation="feature_check")


class ArgumentBuilder(ABC):
    """
    Translates HuggingFace model config + user settings into
    backend-native configuration.
    """

    @abstractmethod
    def build_args(
        self,
        base_model: str,
        num_gpus: int = 4,
        lora_config: Optional[Dict[str, Any]] = None,
        parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None,
        rollout_config: Optional[Dict[str, Any]] = None,
        checkpoint_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """
        Generate backend-specific configuration.

        Returns:
            Miles: argparse.Namespace (Megatron CLI args)
            NeMo RL: dict (MasterConfig TypedDict)
        """
        ...


class DataConverter(ABC):
    """
    Converts between canonical Tinker Datum format and
    backend-native training data format.
    """

    @abstractmethod
    def forward_to_backend(
        self,
        data: List[Datum],
        args: Any,
    ) -> Any:
        """
        Convert Tinker Datum list to backend format for forward pass.

        Returns:
            Miles: dict with List[Tensor] values (rollout_data)
            NeMo RL: BatchedDataDict with Tensor [B, S] values
        """
        ...

    @abstractmethod
    def forward_backward_to_backend(
        self,
        data: List[Datum],
        loss_fn: str,
        args: Any,
    ) -> Any:
        """
        Convert Tinker Datum list to backend format for training.

        Returns:
            Backend-native training data.
        """
        ...

    @abstractmethod
    def backend_to_forward_result(
        self,
        result: Any,
        data: List[Datum],
    ) -> Dict[str, Any]:
        """
        Convert backend forward result to Tinker ForwardOutput format.

        Returns:
            {"loss_fn_outputs": [...], "metrics": {...}}
        """
        ...

    @abstractmethod
    def backend_to_forward_backward_result(
        self,
        result: Any,
        data: List[Datum],
    ) -> Dict[str, Any]:
        """
        Convert backend training result to Tinker ForwardBackwardOutput.

        Returns:
            {"loss_fn_outputs": [...], "metrics": {...}}
        """
        ...
