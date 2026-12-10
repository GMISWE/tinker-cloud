"""
NeMo RL backend implementation.

Implements TrainingBackend using NeMo RL's Policy push-mode API.

Key design: R9 Buffering Strategy
  - forward_backward() BUFFERS data (no GPU work yet)
  - apply_optimizer_step() calls policy.train() ONCE with all buffered data,
    then syncs weights to inference engine and clears the buffer.

This matches NeMo RL's training model where policy.train() always couples
forward + backward + optimizer.step() in a single call.
"""
import asyncio
import logging
import math
import weakref
from contextlib import asynccontextmanager
from pathlib import Path
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

from ..base import BackendError, BackendHandle, ModelFailed, SampleRequestError, TrainingBackend
from ..common.errors import NonFiniteGradNorm
from ..common.scheduler import GroupScheduler, PassKey, one_at_a_time, pass_key
from ...utils.model_config import is_vlm_config, read_raw_hf_config
from ..objectives import classification_spec
from ..http_pool import HttpClientPool
from ...models.requests import Datum, OptimParams
from .config import NemoRLConfig
from ...core.loss_registry import clip_metrics, clip_thresholds
from ...checkpoints.interchange import export_hf_adapter, stage_hf_adapter


logger = logging.getLogger(__name__)


# Default maximum number of forward_backward() calls that can be buffered
# before apply_optimizer_step() must be called. Prevents unbounded memory growth.
DEFAULT_MAX_BUFFER_SIZE = 64

# The losses whose step loss is ClippedPGLossFn with the call's clip range.
_CLIPPED_LOSS_FNS = frozenset({"ppo", "cispo"})


def _set_event() -> asyncio.Event:
    event = asyncio.Event()
    event.set()
    return event


@dataclass
class NemoRLHandle(BackendHandle):
    """NeMo RL-specific runtime state."""

    policy: Any = None               # nemo_rl.models.policy.lm_policy.Policy
    policy_generation: Any = None    # SGLangGeneration or Policy (if colocated)
    cluster: Any = None              # RayVirtualCluster the trainer runs on
    inference_cluster: Any = None    # RayVirtualCluster vLLM runs on when not colocated (specs/021)
    train_dp: int = 1                # trainer data-parallel size, read back from the Policy
    http_pool: Any = None            # the backend's HttpClientPool (refit routes on the split, D16)
    config: Dict = field(default_factory=dict)   # Full config dict
    tokenizer: Any = None            # HuggingFace tokenizer
    loss_fn: Any = None              # TinkerSumPGLoss instance (RL)
    data_buffer: List = field(default_factory=list)  # R9 buffering
    max_buffer_size: int = DEFAULT_MAX_BUFFER_SIZE  # CHK006: bound buffer growth
    image_preprocessor: Any = None   # ImagePreprocessor (VLM only)
    colocated_inference: bool = True
    refit_memory_ratio: float = 0.3      # share of free GPU memory for the IPC refit buffer
    created_at: str = ""
    training_run_id: str = ""
    debug_train_only: bool = False   # NEMORL_DEBUG_TRAIN_ONLY at create
    loss_fn_name: str = ""               # String name from last forward_backward()
    loss_fn_config: Optional[Dict[str, float]] = None  # per-call hyperparameters of the buffered batch
    generation_state: str = "generation_ready"  # "generation_ready" | "training_ready"
    _generation_state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    in_flight_samples: int = 0           # samples admitted to the engine and not yet returned
    next_leader: int = 0                 # round-robin cursor over the DP-leader HTTP servers
    _samples_drained: asyncio.Event = field(default_factory=lambda: _set_event())  # set while in_flight_samples == 0
    _training_lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # training ops vs the sampling path on the workers
    ref_logprob_accumulator: Any = None  # Lazy _RefLogprobAccumulator (BUG-015)
    staleness_k: int = 0                 # Declared max sampler staleness (A4, specs/012)
    generation_synced_version: int = 0   # ver(S): weight version the inference engine holds
    dyn_mb_base: int = 0                 # Base dynamic-batching token budget (A5, specs/013)
    adam_mismatch_warned: bool = False   # the P4 AdamParams-mismatch warning fired once
    training_resident: bool = False      # model+optimizer GPU-resident in train mode; when
                                         # True the per-step prepare_for_training (BUG-005,
                                         # ~0.35 s/call, Q3-R2 phase decomposition) is skipped.
                                         # Invalidated by every offload path (refit, ckpt load).
    # The model's training operations, each alone, in arrival order; set by create_model, so a
    # handle built otherwise has none. It stays closed after the delete, for as long as the handle.
    scheduler: GroupScheduler = field(init=False, repr=False)
    torn_down: bool = False              # the model's workers and placement groups are released
    # One release of a failed model's workers at a time: its delete waits for the release the failure started.
    _release_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class NemoRLBackend(TrainingBackend[NemoRLHandle]):
    config: NemoRLConfig
    # TinkerSumCELoss / TinkerSumPGLoss (cispo is its use_cispo); dro has no NeMo RL loss.
    SUPPORTED_LOSS_FNS = frozenset({"cross_entropy", "importance_sampling", *_CLIPPED_LOSS_FNS})
    SUPPORTED_OPTIMIZERS = frozenset({"adamw"})   # no Muon on this path
    """
    NeMo RL backend — uses Policy.train() push-mode API.

    Implements the R9 buffering strategy: forward_backward() buffers data,
    apply_optimizer_step() calls policy.train() once with all buffered data.
    """

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        # known keys -> typed config; the rest are raw MasterConfig overrides
        self.config, self.overrides = NemoRLConfig.split_overrides(overrides)
        self._converter = None
        self._builder = None
        # Every model's scheduler, for close(); a deleted model's goes with its handle.
        self._schedulers: "weakref.WeakSet[GroupScheduler]" = weakref.WeakSet()
        # One persistent connection pool per vLLM worker server this process
        # samples from. Keep-alive expiry sits under uvicorn's 5 s so a reused
        # connection is never one the worker already closed; no read timeout,
        # a generation is bounded by its max_tokens on the engine side.
        self._http_pool = HttpClientPool(
            max_connections=self.config.vllm_max_connections,
            keepalive_expiry=2.0,
            timeout=httpx.Timeout(connect=5.0, read=None, write=None, pool=None),
        )

    @property
    def converter(self):
        if self._converter is None:
            from .converter import NemoRLDataConverter
            self._converter = NemoRLDataConverter()
        return self._converter

    @property
    def builder(self):
        if self._builder is None:
            from .builder import NemoRLArgumentBuilder
            self._builder = NemoRLArgumentBuilder(overrides=self.overrides, config=self.config)
        return self._builder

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
    ) -> NemoRLHandle:
        raw_config = await asyncio.to_thread(read_raw_hf_config, base_model)
        classification = classification_spec(raw_config)
        if classification is not None:
            raise BackendError(
                f"NeMo RL is a language-modeling backend; {base_model!r} declares a "
                f"{classification.objective.value} head, which needs the megatron_bridge "
                f"backend",
                backend="nemo_rl", operation="create_model",
            )
        debug_train_only = self.config.debug_train_only
        staleness_k = self.config.staleness_k
        try:
            logger.info("[%s] Creating NeMo RL model %s", request_id, model_id)

            config_dict, hf_path = await asyncio.to_thread(
                self.builder.build_args,
                base_model=base_model,
                num_gpus=num_gpus,
                lora_config=lora_config,
                parallelism=parallelism,
                rl_config=rl_config,
                rollout_config=rollout_config,
            )
            logger.info("[%s] NeMo RL config built, hf_path=%s", request_id, hf_path)

            colocated_inference = self.config.colocated and not debug_train_only
            components = await asyncio.to_thread(
                _init_nemo_rl_components,
                config_dict=config_dict,
                checkpoint_path=None,
                debug_train_only=debug_train_only,
                colocated_inference=colocated_inference,
                refit_memory_ratio=self.config.refit_buffer_memory_ratio,
            )
            policy, policy_generation, cluster, inference_cluster, tokenizer, loss_fn, train_dp = components
            try:
                inference_endpoints = _worker_server_roots(policy_generation)
                if not colocated_inference and policy_generation is not None:
                    # One vLLM leader, so one HTTP server, per TP group of the inference GPUs.
                    expected = self.config.inference_gpu_count // self.config.split_inference_tp
                    if len(inference_endpoints) != expected:
                        raise BackendError(
                            f"{len(inference_endpoints)} vLLM leader(s) reported, expected "
                            f"{expected} (inference_gpus={self.config.inference_gpus}, "
                            f"inference_tp={self.config.split_inference_tp})",
                            backend="nemo_rl", operation="create_model",
                        )

                handle = NemoRLHandle(
                    model_id=model_id,
                    backend_type="nemo_rl",
                    # vLLM max_model_len equals the policy's max_total_sequence_length
                    context_length=config_dict["policy"]["max_total_sequence_length"],
                    max_topk_logprobs=self.config.vllm_max_logprobs,
                    policy=policy,
                    policy_generation=policy_generation,
                    cluster=cluster,
                    inference_cluster=inference_cluster,
                    train_dp=train_dp,
                    http_pool=self._http_pool,
                    config=config_dict,
                    tokenizer=tokenizer,
                    loss_fn=loss_fn,
                    hf_path=hf_path,
                    colocated_inference=colocated_inference,
                    refit_memory_ratio=self.config.refit_buffer_memory_ratio,
                    created_at=datetime.now().isoformat(),
                    training_run_id=model_id,
                    debug_train_only=debug_train_only,
                    staleness_k=staleness_k,
                    inference_endpoints=inference_endpoints,
                )
                if staleness_k > 0:
                    logger.info(
                        "[%s] NEMORL_STALENESS_K=%d: inference-engine refit deferred "
                        "while latest - synced <= k; ver(S) certified per sample",
                        request_id, staleness_k,
                    )


                if is_vlm_config(raw_config):
                    from .image_utils import ImagePreprocessor
                    handle.image_preprocessor = ImagePreprocessor(hf_path)
                    logger.info("[%s] VLM detected: %s", request_id, hf_path)

                self._open_scheduler(handle)
                logger.info("[%s] NeMo RL model %s created successfully", request_id, model_id)
                return handle
            except BaseException:
                # No handle reaches the service, so nothing else can release this model.
                await asyncio.to_thread(_release_clusters, inference_cluster, cluster)
                raise

        except BackendError:
            raise
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="create_model", original_error=e,
            ) from e

    async def forward(
        self,
        handle: NemoRLHandle,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Forward-only pass — compute logprobs without gradients.

        After init+refit, training workers have offloaded weights to CPU.
        Must sleep vLLM, move model to GPU, compute, then refit to restore.
        """
        try:
            batched_data = self.converter.forward_to_backend(data, handle.config)

            # Pad for dp_size alignment (get_logprobs uses shard_by_batch_size)
            dp_size = handle.train_dp
            mbs = handle.config["policy"]["train_micro_batch_size"]
            batched_data = await asyncio.to_thread(
                _maybe_pad_batch, batched_data, dp_size, mbs, handle.image_preprocessor,
            )

            result = await handle.scheduler.submit_pass(
                pass_key(handle.model_id, "forward", loss_fn, loss_fn_config), batched_data)

            # No refit after forward(): read-only pass, inference weights already in
            # sync. Refitting here crashes (stale DTensor sharding after CPU→CUDA →
            # NCCL error in full_tensor()); refit only follows apply_optimizer_step().

            return self.converter.backend_to_forward_result(
                result, data, loss_fn=loss_fn,
            )

        except BackendError:
            raise
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="forward", original_error=e,
            ) from e

    async def forward_backward(
        self,
        handle: NemoRLHandle,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Buffer incoming data per R9 strategy. NO GPU training work yet.

        Data is converted and appended to handle.data_buffer.
        Actual training happens in apply_optimizer_step().

        Deferred contract: Returns {"metrics": {}, "deferred": True,
        "loss_fn_outputs": []}. Real metrics at optim_step time.

        Ordering: the append runs on the model's scheduler, so concurrent
        forward_backward calls reach the buffer each alone, in arrival order,
        and one submitted during an optimizer step lands in the next step's buffer.

        Constraints:
        - Buffer bounded by max_buffer_size (default 64, raises on overflow)
        - All microbatches must have identical field keys
        - Microbatch ordering is preserved (FIFO)
        """
        try:
            # Empty data is a normal GRPO condition (all advantages zero in batch).
            # Return a no-op deferred result — training skips this batch.
            if not data:
                logger.warning(
                    "forward_backward: empty data for %s — no-op (all advantages likely zero)",
                    handle.model_id,
                )
                # through the scheduler all the same: a deleted model refuses it with the closed error
                await handle.scheduler.submit_barrier(_nothing)
                return {
                    "loss_fn_output_type": loss_fn,
                    "metrics": {},
                    "deferred": True,
                    "loss_fn_outputs": [],
                }

            # Convert before submitting: CPU-bound, so it overlaps a running step
            _t_conv = time.time()
            batched_data = self.converter.forward_backward_to_backend(
                data, loss_fn, handle.config,
                image_preprocessor=handle.image_preprocessor,
            )
            _dt_conv = time.time() - _t_conv

            buffer_len = await handle.scheduler.submit_pass(
                pass_key(handle.model_id, "forward_backward", loss_fn, loss_fn_config), batched_data)

            logger.info(
                "Buffered microbatch %d for model %s (%d samples)",
                buffer_len, handle.model_id, len(data),
            )

            # CHK010: deferred contract — empty metrics, real metrics at optim_step.
            #
            # loss_fn_outputs by path:
            # - cross_entropy (SFT + forward_backward_custom coefficients): zero
            #   placeholders, shape-matched to `weights`, so client-side strict
            #   zip(logprobs, weights) survives (supervised/train.py, SDK custom path).
            # - RL loss fns: EMPTY list. This is the published deferred contract
            #   tinker-cookbook rl/train.py (T062) branches on — "forward_backward
            #   returns empty logprobs" — to consume the real per-sample logprobs
            #   from the matching optim_step response instead. Per-datum empty
            #   entries here would make that branch unreachable (001-P3 gap).
            placeholder_outputs = []
            for datum in data if loss_fn == "cross_entropy" else []:
                weights = datum.loss_fn_inputs.get("weights")
                n = len(weights.values) if weights is not None else 0
                placeholder_outputs.append({
                    "logprobs": {"data": [0.0] * n, "shape": [n], "dtype": "float32"},
                })
            logger.info(
                "fb phases (s): {'convert': %.3f} samples=%d placeholder_zeros=%d",
                _dt_conv, len(data),
                sum(len(p["logprobs"]["data"]) for p in placeholder_outputs),
            )
            return {
                "loss_fn_output_type": loss_fn,
                "metrics": {},
                "deferred": True,
                "loss_fn_outputs": placeholder_outputs,
            }

        except BackendError:
            raise
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="forward_backward", original_error=e,
            ) from e

    async def apply_optimizer_step(self, handle: NemoRLHandle, optim_params: OptimParams) -> Dict[str, Any]:
        return await handle.scheduler.submit_barrier(lambda: self._apply_optimizer_step(handle, optim_params))

    async def _apply_optimizer_step(
        self,
        handle: NemoRLHandle,
        optim_params: OptimParams,
    ) -> Dict[str, Any]:
        """
        Execute single policy.train() call with all buffered data.

        1. Take the buffer (concatenate + clear)
        2. Pad partial batch if needed (dp_size alignment)
        3. Set the request's learning rate
        4. Call policy.train(all_data, loss_fn)
        5. Sync weights to inference engine (refit)
        6. Return real training metrics

        Buffer-batch relationship: NeMo RL processes ALL buffered data
        regardless of train_global_batch_size. Micro-batching is controlled
        by train_micro_batch_size. Ensure config matches expected total.

        Failure: the buffer is cleared BEFORE policy.train(), so a failed step
        takes its batch with it. On the DTensor worker the model trains on:
        the client sends the forward_backward() data again. That worker takes
        no step on a gradient norm that is not finite, and the step fails by
        name with the weights and their version where they were. The Megatron
        worker stops a training pass where it failed and leaves its rerun
        state machine mid-pass, so any exception out of policy.train() there
        fails the model (ModelFailed): its workers are released and it can
        only be deleted. So does a norm that is not finite coming back from
        it: that worker has no guard on its step.
        """
        try:
            if not handle.data_buffer:
                # Empty buffer is normal when forward_backward received
                # empty data (GRPO all-zero advantages). No-op — no GPU work.
                logger.warning(
                    "apply_optimizer_step: empty buffer for %s — no-op",
                    handle.model_id,
                )
                return {
                    "success": True,
                    "grad_norm": 0.0,
                    "learning_rates": [],
                    "model_id": handle.model_id,
                    "metrics": {},
                    "loss_fn_outputs": [],
                }

            # Take the buffer and its loss config, leaving both empty for the next
            # step, so a failed concatenation or train still clears them.
            buffered_batches = handle.data_buffer
            handle.data_buffer = []
            num_buffered = len(buffered_batches)
            step_loss_config = handle.loss_fn_config
            handle.loss_fn_config = None

            phases: Dict[str, float] = {}  # Q3-R2 per-step cost decomposition
            _t = time.time()
            all_data = await asyncio.to_thread(_concatenate_batches, buffered_batches)
            phases["concat"] = time.time() - _t

            original_size = all_data.size

            # Pad partial batch if needed — policy.train() → shard_by_batch_size()
            # asserts batch_size % dp_size == 0, so a partial batch will crash.
            # Use NeMo RL's maybe_pad_last_batch to pad with sample_mask=0.
            dp_size = handle.train_dp
            mbs = handle.config["policy"]["train_micro_batch_size"]
            all_data = await asyncio.to_thread(
                _maybe_pad_batch, all_data, dp_size, mbs, handle.image_preprocessor,
            )
            if all_data.size != original_size:
                logger.info(
                    "Padded partial batch from %d to %d samples "
                    "(dp_size=%d, mbs=%d, padding samples have sample_mask=0)",
                    original_size, all_data.size, dp_size, mbs,
                )

            logger.info(
                "Executing policy.train() with %d buffered microbatches for %s",
                num_buffered, handle.model_id,
            )

            _set_learning_rate(handle.policy, optim_params.learning_rate)
            # betas/eps are fixed at creation by the builder; the worker
            # exposes no setter, so warn loudly if a client requests
            # different values.
            _warn_on_adam_mismatch(handle, optim_params.model_dump())

            # The scheduler runs this step alone among the model's training operations;
            # _training_lock keeps the sampling path (wake, refit) and the frozen-reference
            # pass off the workers while it sleeps vLLM, trains and refits.
            async with handle._training_lock:
                # Transition to training state — generation requests after this
                # point wait on _training_lock in _ensure_generation_ready() —
                # then drain the samples already admitted and sleep the engine.
                # On the split layout nothing is taken: samples keep running
                # across the step and the refit (D16).
                await _take_engine_for_training(handle)

                try:
                    # BUG-005 fix: NeMo RL requires prepare_for_training() before
                    # policy.train() to move model+optimizer from CPU→CUDA and set
                    # model.train(). Without this, the model stays on CPU after
                    # generation's offload_after_refit() and loss.backward() fails
                    # with "element 0 of tensors does not require grad".
                    if not handle.training_resident:
                        logger.info("Preparing policy for training (CPU→CUDA + train mode)")
                        _t = time.time()
                        await asyncio.to_thread(handle.policy.prepare_for_training)
                        phases["prepare"] = time.time() - _t
                        handle.training_resident = True
                    else:
                        # Q3-R2 adoption fix: nothing offloaded since the last train
                        # call, so the BUG-005 invariant already holds.
                        phases["prepare"] = 0.0

                    # The ratio's denominator is the client's sampling logprobs
                    # (Tinker contract). The earlier BUG-011 recompute against the
                    # current weights forced ratio == 1 and dropped the
                    # train/sample mismatch; the ~0.003 ratio it masked was the
                    # BUG-012 alignment defect, fixed in the converter.

                    active_loss_fn = _step_loss_fn(handle, step_loss_config)

                    # Pass gbs=actual size so NeMo RL shards correctly instead of
                    # defaulting to config train_global_batch_size.
                    _ensure_dyn_mb_budget(handle, all_data)
                    _t = time.time()
                    megatron = handle.config["policy"]["megatron_cfg"]["enabled"]
                    try:
                        train_result = await asyncio.to_thread(
                            handle.policy.train,
                            data=all_data,
                            loss_fn=active_loss_fn,
                            eval_mode=False,
                            gbs=all_data.size,
                        )
                    except Exception as e:
                        if not megatron:
                            raise
                        raise await _fail_model(handle, _last_line(e), "apply_optimizer_step") from e
                    phases["train"] = time.time() - _t

                    logger.info(
                        "policy.train() result: loss=%s, grad_norm=%s, keys=%s, mb_metrics=%s",
                        train_result.get("loss"), train_result.get("grad_norm"),
                        list(train_result.keys()),
                        {k: v for k, v in train_result.get("all_mb_metrics", {}).items()},
                    )

                    grad_norm = float(train_result["grad_norm"])
                    if not math.isfinite(grad_norm):
                        if megatron:
                            raise await _fail_model(
                                handle, f"policy.train returned grad norm {grad_norm}", "apply_optimizer_step")
                        # The DTensor worker took no step on this norm and zeroed the gradients: the
                        # weights and their version stay and no refit is owed. The engine this step
                        # put to sleep wakes with the weights it holds; left asleep, the next sample
                        # never returns (read 2026-12-09: none in 300 s).
                        if handle.policy_generation is not None and not handle.debug_train_only:
                            await asyncio.to_thread(_wake_generation_stale, handle.policy,
                                                    handle.policy_generation, handle.colocated_inference)
                            if handle.colocated_inference:
                                handle.training_resident = False   # the wake offloaded the policy
                        raise NonFiniteGradNorm(grad_norm)

                    # BUG-015: weights advanced — the version bumps so pinned
                    # samplers (e.g. DPO's frozen reference) stop matching the
                    # live engine; it bumps AFTER the swap (D16).
                    _t = time.time()
                    await _advance_weights(handle)
                    phases["refit"] = time.time() - _t

                    # Transition back to generation_ready — sampling can now
                    # call generate() directly without offload/refit overhead.
                    async with handle._generation_state_lock:
                        handle.generation_state = "generation_ready"
                finally:
                    # If training failed before refit, reset state so sampling
                    # doesn't get permanently stuck in training_ready.
                    async with handle._generation_state_lock:
                        # a failed model keeps "training_ready": no sample is admitted to its killed engine
                        if handle.generation_state == "training_ready" and handle.failure is None:
                            logger.warning(
                                "apply_optimizer_step failed before refit for %s "
                                "— resetting generation_state to generation_ready",
                                handle.model_id,
                            )
                            handle.generation_state = "generation_ready"

            # policy.train() returns the loss summed over the datums: read at DP 2 and 4 on both workers
            # (tests/gpu/test_nemo_rl_reported_metrics.py). Hypothesis: the same holds at CP above 1.
            result = self.converter.backend_to_forward_backward_result(
                train_result, [], loss_fn=handle.loss_fn_name,
            )

            # Extract per-sample training logprobs from curr_logprobs [B, S-1].
            # curr_logprobs are computed on pre-optimizer weights (correct KL semantics).
            # Use token_mask to extract response-only logprobs matching Miles format.
            _t = time.time()
            curr_logprobs = train_result.get("curr_logprobs")
            if curr_logprobs is None:
                # both losses emit them; none back means the policy worker dropped them
                raise BackendError(f"policy.train returned no curr_logprobs for {handle.loss_fn_name}: "
                                   "the step's loss_fn_outputs would be empty", backend="nemo_rl",
                                   operation="optim_step")
            loss_fn_outputs = _extract_loss_fn_outputs(curr_logprobs, all_data, original_size)
            phases["extract"] = time.time() - _t
            logger.info(
                "optim_step phases (s): %s",
                {k: round(v, 3) for k, v in phases.items()},
            )

            metrics = dict(result.get("metrics", {}))
            if handle.loss_fn_name in _CLIPPED_LOSS_FNS:
                metrics.update(clip_metrics(clip_thresholds(handle.loss_fn_name, step_loss_config)))

            return {
                "success": True,
                "grad_norm": result.get("grad_norm", 0.0),
                "learning_rates": [],
                "model_id": handle.model_id,
                "metrics": metrics,
                "loss_fn_outputs": loss_fn_outputs,
                # A4 ver(S): post-step version state for driver-side accounting
                "weight_version": handle.weight_version,
                "generation_synced_version": handle.generation_synced_version,
            }

        except BackendError:
            raise
        except NonFiniteGradNorm as e:
            raise BackendError(str(e), backend="nemo_rl", operation="apply_optimizer_step") from e
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="apply_optimizer_step", original_error=e,
            ) from e

    async def update_inference_weights(self, handle: NemoRLHandle) -> None:
        return await handle.scheduler.submit_barrier(lambda: self._update_inference_weights(handle))

    async def _update_inference_weights(self, handle: NemoRLHandle) -> None:
        """Sync weights between training policy and inference engine."""
        try:
            if handle.policy_generation is not None:
                async with handle._training_lock:
                    await _take_engine_for_training(handle)
                    await _refit(handle)
                    if handle.colocated_inference:
                        handle.training_resident = False  # refit offloaded the policy
                    async with handle._generation_state_lock:
                        handle.generation_state = "generation_ready"
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="update_inference_weights",
                original_error=e,
            ) from e

    async def save_checkpoint(
        self,
        handle: NemoRLHandle,
        root: Path,
        step: Optional[int] = None,
        persist: bool = True,   # the TrainingBackend signature
    ) -> None:
        """Save model checkpoint via policy.save_checkpoint()."""
        if not persist:
            # ephemeral sampler save: the refit already delivered the weights, so it waits for no step
            return
        await handle.scheduler.submit_barrier(lambda: self._save_checkpoint(handle, root, step))

    async def _save_checkpoint(self, handle: NemoRLHandle, root: Path, step: Optional[int]) -> None:
        try:
            local_path = str(root)

            weights_path = f"{local_path}/weights"
            # Only the DTensor v2 worker takes a save format; Policy.save_checkpoint
            # refuses one for the Megatron worker, which writes its own format.
            save_format = ({} if handle.config["policy"]["megatron_cfg"]["enabled"]
                           else {"checkpointing_cfg": handle.config["checkpointing"]})

            # Optimizer state rides beside the weights so load_weights(optimizer=true)
            # can restore it; LoRA moments are small. The save reads the training
            # state: after a refit it is offloaded, and the Megatron worker's offload
            # frees its parameter buffers (megatron.core ParamAndGradBuffer.offload_to_cpu
            # resizes their storage to 0), so make it resident first, as forward() does
            # and as NeMo RL's GRPO loop does (prepare_for_training before save_checkpoint).
            async with handle._training_lock:
                await _take_engine_for_training(handle)
                if not handle.training_resident:
                    await asyncio.to_thread(handle.policy.prepare_for_training)
                    handle.training_resident = True
                await asyncio.to_thread(
                    handle.policy.save_checkpoint,
                    weights_path=weights_path,
                    optimizer_path=f"{local_path}/optimizer",
                    **save_format,
                )

            # LoRA runs write the PEFT pair under <weights>/model; publish it
            # as the cross-backend interchange artifact (specs/007 §2.1).
            await asyncio.to_thread(
                export_hf_adapter, f"{weights_path}/model", local_path,
            )

            logger.info("NeMo RL checkpoint saved to %s (step %s)", local_path, step)

        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="save_checkpoint", original_error=e,
            ) from e

    async def load_checkpoint(
        self,
        handle: NemoRLHandle,
        root: Path,
        optimizer: bool = False,   # the TrainingBackend signature
    ) -> None:
        """Load checkpoint weights (and, on request, optimizer state) into the
        policy workers, then sync to the inference engine."""
        await handle.scheduler.submit_barrier(lambda: self._load_checkpoint(handle, root, optimizer))

    async def _load_checkpoint(self, handle: NemoRLHandle, root: Path, optimizer: bool) -> None:
        import os

        try:
            local_path = str(root)
            weights_path = _stage_foreign_adapter(local_path)
            optimizer_path = None
            if optimizer:
                optimizer_path = f"{local_path}/optimizer"
                if not os.path.isdir(optimizer_path):
                    raise BackendError(
                        f"Checkpoint {root} carries no optimizer state",
                        backend="nemo_rl", operation="load_checkpoint",
                    )

            await asyncio.to_thread(
                _policy_load_checkpoint, handle.policy, weights_path, optimizer_path,
            )

            if handle.policy_generation is not None and not handle.debug_train_only:
                # The policy was offloaded after the last refit, so the loaded
                # parameters sit on CPU; the refit streams DTensors and needs
                # them on GPU (all_gather has no CPU backend). Same sequence as
                # after an optimizer step: drain, prepare_for_training, refit.
                async with handle._training_lock:
                    await _quiesce_generation(handle)
                    if not handle.training_resident:
                        await asyncio.to_thread(handle.policy.prepare_for_training)
                        handle.training_resident = True
                    logger.info("Refitting policy generation after checkpoint load for %s", handle.model_id)
                    await _refit(handle)
                    if handle.colocated_inference:
                        handle.training_resident = False  # the refit offloaded the policy
                    async with handle._generation_state_lock:
                        handle.generation_state = "generation_ready"
            else:
                handle.training_resident = False  # loaded state may not be GPU-resident
                async with handle._generation_state_lock:
                    handle.generation_state = "generation_ready"

            logger.info("NeMo RL checkpoint loaded from %s", root)

        except BackendError:
            raise
        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="load_checkpoint", original_error=e,
            ) from e

    async def delete_model(self, handle: NemoRLHandle) -> None:
        """Tear down NeMo RL Policy and release GPU resources. The model's scheduler
        closes with the delete, failed or not: what is queued behind it, and what
        is submitted after it, gets the scheduler's closed error. A failed model
        released its workers at the failure: its delete waits for that release,
        and runs it again only if it did not finish."""
        if handle.failure is not None:
            await _release_failed(handle)
            return
        ran = False

        async def delete() -> None:
            nonlocal ran
            ran = True
            await self._delete_model(handle)

        try:
            await handle.scheduler.submit_barrier(delete)
        except BackendError:
            if handle.failure is not None:   # the model failed while this delete waited behind the step
                await _release_failed(handle)
                return
            if ran or handle.torn_down:   # the teardown's own fault, or a model already gone: the caller hears it
                raise
            # The scheduler closed before this delete ran: an earlier delete failed half-way (the
            # service keeps such a model, so its retry lands here) or the worker died. Nothing runs
            # on a closed scheduler, so the teardown runs here, or the policy and generation workers
            # an earlier failure left stay up.
            await self._tear_down(handle)

    async def _delete_model(self, handle: NemoRLHandle) -> None:
        try:
            await self._tear_down(handle)
        finally:
            # a teardown that failed half-way leaves no policy fit to train on
            handle.scheduler.abandon("model deleted")

    async def _tear_down(self, handle: NemoRLHandle) -> None:
        try:
            # Warn and discard pending buffered data on deletion.
            if handle.data_buffer:
                logger.warning(
                    "Deleting model %s with %d buffered microbatches "
                    "(data will be discarded without training)",
                    handle.model_id, len(handle.data_buffer),
                )
                handle.data_buffer.clear()

            # No sample may be mid-flight on an engine being torn down.
            async with handle._training_lock:
                await _drain_samples(handle)

            try:
                if handle.policy is not None:
                    await asyncio.to_thread(handle.policy.shutdown)
                    logger.info("NeMo RL policy shut down for %s", handle.model_id)

                if handle.policy_generation is not None and handle.policy_generation is not handle.policy:
                    # VllmGeneration.shutdown catches its own failures and reports False.
                    if await asyncio.to_thread(handle.policy_generation.shutdown):
                        logger.info("NeMo RL generation shut down for %s", handle.model_id)
                    else:
                        logger.warning("delete_model: generation shutdown failed for %s", handle.model_id)
            finally:
                # Release the placement groups even when a shutdown above raised; a named group
                # left to the garbage collector blocks the next create_model (BUG-014).
                await asyncio.to_thread(_release_clusters, handle.inference_cluster, handle.cluster)

            handle.torn_down = True
            logger.info("NeMo RL model %s deleted", handle.model_id)

        except Exception as e:
            raise BackendError(
                str(e), backend="nemo_rl", operation="delete_model", original_error=e,
            ) from e

    async def get_logprobs(
        self,
        handle: NemoRLHandle,
        data: List[Datum],
    ) -> List[Any]:
        """Compute logprobs via policy.get_logprobs()."""
        result = await self.forward(handle, data, loss_fn="cross_entropy")
        logprobs_list = []
        for output in result.get("loss_fn_outputs", []):
            lp = output.get("logprobs", {})
            logprobs_list.append(lp.get("data", []))
        return logprobs_list

    async def sample(
        self,
        handle: NemoRLHandle,
        request_id: str,
        prompt_tokens: List[int],
        num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None,
        prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None,
        topk_sample_logprobs: int = 0,
        topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        """Sample over the vLLM workers' HTTP servers, one request per call.

        specs/019: rows complete independently of other samples, a cancelled
        sample aborts its own generation, and an engine error fails only its
        own sample.

        BUG-015: `pinned_version` is the weight version a snapshot sampler was
        created at. The live vLLM engine is refit to the current policy every
        optim step, so a pinned sampler's compute_logprobs must NOT be served
        from it once versions diverge. v0-pinned samplers (DPO's frozen
        reference) are served from NeMo RL's built-in frozen reference model.
        """
        from ..common.sampling.generation import sample_over_http

        # BUG-015 routing: version-pinned logprob reads
        if prompt_logprobs and pinned_version is not None and pinned_version != handle.weight_version:
            if pinned_version == 0:
                if topk_prompt_logprobs or topk_sample_logprobs:
                    raise SampleRequestError(
                        "top-k logprobs are not served from the frozen reference model (v0 sampler)",
                        backend="nemo_rl",
                    )
                return await self._reference_prompt_logprobs(handle, prompt_tokens)
            logger.warning(
                "[%s] sampler pinned at v%s but live weights at v%s — serving from "
                "LIVE weights (known-wrong; needs version-pinned sampling, 003)",
                request_id, pinned_version, handle.weight_version,
            )

        if handle.policy_generation is None:
            raise BackendError(
                "generation engine not initialized (debug_train_only mode?)",
                backend="nemo_rl", operation="sample",
            )
        # Admitted to a ready engine and counted while it runs; a colocated
        # training op waits for the count to drain before it takes the engine.
        async with _sampling_slot(handle):
            # D16: the stamp is the engine version at submission. Colocated,
            # the engine cannot change while this sample is admitted, so it is
            # exact; on the split layout a refit may land mid-sequence, so it
            # is a lower bound (tokens come from this version or newer).
            served_v = handle.generation_synced_version
            result = await sample_over_http(
                handle, self._http_pool, request_id, prompt_tokens, num_samples,
                sampling_params or {}, prompt_logprobs,
                topk_sample_logprobs=topk_sample_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
            )
        latest_v = handle.weight_version
        # ver(S) monitor (A4): colocated, certify the served version against
        # the declared bound. On the split layout the span is the client's to
        # bound (max_steps_off_policy); the two stamps report it.
        if handle.colocated_inference and latest_v - served_v > handle.staleness_k:
            raise BackendError(
                f"ver(S) certificate violation: served v{served_v}, latest "
                f"v{latest_v}, staleness {latest_v - served_v} > declared "
                f"k={handle.staleness_k}",
                backend="nemo_rl", operation="sample",
            )
        result["weight_version"] = served_v
        result["latest_weight_version"] = latest_v
        return result

    async def _reference_prompt_logprobs(
        self, h: "NemoRLHandle", prompt_tokens: List[int],
    ) -> Dict[str, Any]:
        """Serve compute_logprobs from the frozen reference model (W0).

        BUG-015 fix: DPO's reference sampler is a t=0 snapshot; the policy
        workers already hold frozen W0 (init_reference_model=True), so we call
        NeMo RL's public get_reference_policy_logprobs — no NeMo RL changes.
        Requests are batch-accumulated (DPO fires ~2x batch_size concurrent
        calls per step) and flushed as one call.
        """
        if h.ref_logprob_accumulator is None:
            h.ref_logprob_accumulator = _RefLogprobAccumulator()
        lp = await h.ref_logprob_accumulator.submit(self, h, prompt_tokens)
        # SDK reads prompt_logprobs only; one dummy sequence satisfies the schema.
        return {
            "sequences": [
                {"stop_reason": "length", "tokens": [], "logprobs": [], "text": None}
            ],
            "prompt_logprobs": lp,
        }

    async def _run_reference_logprobs(
        self, h: "NemoRLHandle", prompts: List[List[int]],
    ) -> List[List[Optional[float]]]:
        """One batched frozen-reference logprob pass. GPU lifecycle mirrors
        forward(): sleep vLLM -> prepare_for_training -> compute, NO refit
        (read-only; next generate() re-wakes via the safety net)."""
        import torch
        from nemo_rl.distributed.batched_data_dict import BatchedDataDict

        batch_size = len(prompts)
        max_len = max(len(p) for p in prompts)
        input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
        token_mask = torch.zeros(batch_size, max_len, dtype=torch.float32)
        for i, p in enumerate(prompts):
            input_ids[i, : len(p)] = torch.tensor(p, dtype=torch.long)
            token_mask[i, : len(p)] = 1.0
        data = BatchedDataDict({
            "input_ids": input_ids,
            "input_lengths": torch.tensor([len(p) for p in prompts], dtype=torch.long),
            "token_mask": token_mask,
            "sample_mask": torch.ones(batch_size, dtype=torch.float32),
        })
        dp_size = h.train_dp
        mbs = h.config["policy"]["train_micro_batch_size"]
        data = await asyncio.to_thread(_maybe_pad_batch, data, dp_size, mbs, None)

        async with h._training_lock:
            await _take_engine_for_training(h)
            await asyncio.to_thread(h.policy.prepare_for_training)
            _ensure_dyn_mb_budget(h, data)
            out = await asyncio.to_thread(h.policy.get_reference_policy_logprobs, data)

        ref = out["reference_logprobs"]  # [B_padded, S]; row t = logprob(token_t | <t)
        results: List[List[Optional[float]]] = []
        for i, p in enumerate(prompts):
            row = ref[i]
            vals = row[1: len(p)].tolist()
            # BUG-013 convention: position 0 has no logprob
            results.append([None] + [float(v) for v in vals])
        return results

    def _open_scheduler(self, handle: NemoRLHandle) -> None:
        handle.scheduler = GroupScheduler(
            handle.model_id, one_at_a_time, lambda key, payloads: self._run_pass(handle, key, payloads), "nemo_rl")
        self._schedulers.add(handle.scheduler)

    async def _run_pass(self, handle: NemoRLHandle, key: PassKey, payloads: List[Any]) -> List[Any]:
        """Runs a pass the scheduler hands over. Its admission joins nothing, so a run holds one request and a
        refusal fails that request alone. The buffer's refusals (full, other fields, other loss) run
        here, not before the submit: they read the buffer, which only the scheduler's worker touches."""
        if key.kind == "forward":
            return [await _forward_pass(handle, p) for p in payloads]
        return [_buffer(handle, key, p) for p in payloads]

    async def close(self) -> None:
        for scheduler in list(self._schedulers):
            await scheduler.close("server shutdown")
        await self._http_pool.aclose()

    async def prepare_for_generation(self, handle: NemoRLHandle) -> None:
        """Safety-net refit + wake if the engine was left in training state."""
        if handle.policy_generation is None:
            raise BackendError(
                "generation engine not initialized (debug_train_only mode?)",
                backend="nemo_rl", operation="prepare_for_generation",
            )
        await _ensure_generation_ready(handle)


async def _nothing() -> None:
    pass


async def _forward_pass(handle: NemoRLHandle, batched_data: Any) -> Any:
    # Take the engine away from sampling (drain, then sleep the colocated vLLM to
    # free GPU memory). Left training_ready so a later sample wakes the engine
    # first (weights still in sync: that wake needs no refit). _training_lock keeps
    # the sampling path's wake and refit off the workers mid-pass.
    async with handle._training_lock:
        await _take_engine_for_training(handle)
        # prepare_for_training(), not prepare_for_lp_inference(): the latter moves the Megatron
        # worker's grad buffers to CPU (and its optimizer under offload_optimizer_for_logprob, which
        # the builder turns off), a round trip the next step pays back. train vs eval mode gives
        # identical logprobs (no dropout).
        if not handle.training_resident:
            await asyncio.to_thread(handle.policy.prepare_for_training)
            handle.training_resident = True
        _ensure_dyn_mb_budget(handle, batched_data)
        return await asyncio.to_thread(handle.policy.get_logprobs, batched_data)


def _buffer(handle: NemoRLHandle, key: PassKey, batched_data: Any) -> int:
    """Append one forward_backward's batch to the deferred buffer; the buffer's length after it."""
    loss_fn = key.loss_fn
    loss_fn_config = dict(key.loss_fn_config)
    # Bound the buffer: unbounded growth would hold every batch until a step
    if len(handle.data_buffer) >= handle.max_buffer_size:
        raise BackendError(
            f"Buffer full: {len(handle.data_buffer)} microbatches buffered "
            f"(max_buffer_size={handle.max_buffer_size}). "
            f"Call apply_optimizer_step() to flush the buffer.",
            backend="nemo_rl",
            operation="forward_backward",
        )

    # Every buffered batch carries the same fields: the step concatenates them
    if handle.data_buffer:
        existing_keys = set(handle.data_buffer[0].keys())
        new_keys = set(batched_data.keys())
        if existing_keys != new_keys:
            raise BackendError(
                f"Microbatch field mismatch: buffered has {sorted(existing_keys)}, "
                f"new batch has {sorted(new_keys)}",
                backend="nemo_rl",
                operation="forward_backward",
            )

    # One loss configuration per optimizer step: the buffer trains as
    # a single policy.train() call, so a differing config cannot be honoured.
    if handle.data_buffer and (handle.loss_fn_name, handle.loss_fn_config or {}) != (loss_fn, loss_fn_config):
        raise BackendError(
            f"loss mismatch within one optimizer step: buffered "
            f"{handle.loss_fn_name!r} {handle.loss_fn_config or {}}, new {loss_fn!r} {loss_fn_config}",
            backend="nemo_rl", operation="forward_backward",
        )
    handle.data_buffer.append(batched_data)
    buffer_len = len(handle.data_buffer)
    # Store loss_fn name + config for apply_optimizer_step()
    handle.loss_fn_name = loss_fn
    handle.loss_fn_config = dict(loss_fn_config) if loss_fn_config else None

    return buffer_len


def _step_loss_fn(h: NemoRLHandle, step_loss_config: Optional[Dict[str, float]]):
    """The loss object for this optimizer step. ppo and cispo always rebuild the
    pure-sum PG loss with the call's clip range (Tinker's per-loss defaults when
    the call sends none); h.loss_fn is the unclipped importance_sampling loss."""
    if h.loss_fn_name == "cross_entropy":
        # Pure-sum CE (Tinker contract), not NeMo RL's mean-normalized NLLLossFn
        # (BUG-015). Ships to Ray workers by reference (training is pip
        # install -e'd, so importable in the shared venv on server + workers).
        from .losses import TinkerSumCELoss
        return TinkerSumCELoss()
    if h.loss_fn_name in _CLIPPED_LOSS_FNS:
        from .losses import TinkerSumPGLoss
        low, high = clip_thresholds(h.loss_fn_name, step_loss_config)
        return TinkerSumPGLoss({
            **h.config["loss_fn"],
            "ratio_clip_min": 1.0 - low,
            "ratio_clip_max": high - 1.0,
            # NeMo RL's CISPO: -A * sg(clip(r, 1 - ratio_clip_min, 1 + ratio_clip_max)) * logp
            "use_cispo": h.loss_fn_name == "cispo",
        })
    return h.loss_fn  # TinkerSumPGLoss (importance_sampling, bounds that cannot bind)


async def _ensure_generation_ready(handle: NemoRLHandle) -> None:
    """Ensure the handle is ready for generation.

    Fast path (normal case): generation_state is already "generation_ready"
    after model init or after apply_optimizer_step refit — returns immediately.

    Safety net: if "training_ready" (e.g. pipelined SFT eval while prior
    optim_step is still running), wait for the training lock before refitting.
    Attempting refit while policy.train() is active deadlocks because both
    compete for the same Ray GPU workers.
    """
    async with handle._generation_state_lock:
        if handle.generation_state == "generation_ready":
            return

    # Must wait for any in-progress training to complete before refitting.
    # The _training_lock gates the GPU lifecycle: sleep vLLM → train → refit.
    # Without this, refit calls ray.get() on GPU workers busy with policy.train(),
    # causing a deadlock (BUG-010: pipelined SFT hang at eval boundary).
    logger.info(
        "Generation requested in training_ready state for %s — "
        "waiting for in-progress training to complete",
        handle.model_id,
    )
    async with handle._training_lock:
        if handle.failure is not None:   # the step this sample waited for failed the model: its engine is gone
            raise ModelFailed(handle.failure, backend="nemo_rl", operation="sample")
        # Re-check: training may have completed and already set generation_ready
        async with handle._generation_state_lock:
            if handle.generation_state == "generation_ready":
                return
            in_sync = handle.generation_synced_version == handle.weight_version
            logger.warning(
                "Generation requested with the engine asleep for %s — %s",
                handle.model_id,
                "waking it (weights already in sync)" if in_sync else "performing refit",
            )

        # Training has released GPU resources. A forward-only pass left the
        # engine asleep with current weights: wake it (a refit here trips
        # stale DTensor sharding). After an un-refit optimizer step: refit.
        if in_sync:
            await asyncio.to_thread(
                _wake_generation_stale,
                handle.policy,
                handle.policy_generation,
                handle.colocated_inference,
            )
        else:
            await _refit(handle)
            handle.generation_synced_version = handle.weight_version
        if handle.colocated_inference:
            handle.training_resident = False  # the policy was offloaded either way

        async with handle._generation_state_lock:
            handle.generation_state = "generation_ready"


def _worker_server_roots(policy_generation: Any) -> tuple:
    """The HTTP server root of every DP leader, as the workers reported them
    (NeMo RL reports `http://<ip>:<port>/v1`); () without a generation engine."""
    if policy_generation is None:
        return ()
    roots = []
    for url in policy_generation.dp_openai_server_base_urls:
        if url is None:
            raise BackendError(
                "a vLLM worker reported no HTTP server (expose_http_server unset?)",
                backend="nemo_rl", operation="create_model",
            )
        roots.append(url[:-len("/v1")] if url.endswith("/v1") else url)
    return tuple(roots)


@asynccontextmanager
async def _sampling_slot(handle: NemoRLHandle):
    """Admit one sample to a ready engine and count it while it runs.

    The readiness check and the increment happen under the same lock, so a
    training op flipping the state (_quiesce_generation) either sees this
    sample counted, and waits for it, or excludes it, and it waits on
    _training_lock in _ensure_generation_ready. No sample reaches an engine
    that is being put to sleep.
    """
    while True:
        await _ensure_generation_ready(handle)
        async with handle._generation_state_lock:
            if handle.generation_state == "generation_ready":
                handle.in_flight_samples += 1
                handle._samples_drained.clear()
                break
    try:
        yield
    finally:
        async with handle._generation_state_lock:
            handle.in_flight_samples -= 1
            if handle.in_flight_samples == 0:
                handle._samples_drained.set()


async def _drain_samples(handle: NemoRLHandle) -> None:
    """Stop admitting samples and wait for the admitted ones to return.
    Callers hold _training_lock. The wait is bounded by the in-flight
    samples' own max_tokens, or by their cancel."""
    async with handle._generation_state_lock:
        handle.generation_state = "training_ready"
        in_flight = handle.in_flight_samples
    if in_flight:
        logger.info(
            "Waiting for %d in-flight sample(s) of %s before taking the engine",
            in_flight, handle.model_id,
        )
    await handle._samples_drained.wait()


async def _quiesce_generation(handle: NemoRLHandle) -> None:
    """Take the engine away from sampling: drain, then sleep the colocated
    engine. vLLM neither queues nor rejects a request that arrives while it
    sleeps: it schedules it against offloaded weights. Callers hold
    _training_lock."""
    await _drain_samples(handle)
    if handle.policy_generation is not None and handle.colocated_inference:
        await asyncio.to_thread(handle.policy_generation.finish_generation)


async def _take_engine_for_training(handle: NemoRLHandle) -> None:
    """Colocated: the trainer needs the engine's GPUs, so quiesce. Split
    layout (D16): the engine keeps serving through the step and the refit;
    only load_checkpoint and delete_model drain."""
    if handle.colocated_inference:
        await _quiesce_generation(handle)


async def _refit(handle: NemoRLHandle) -> None:
    """Sync the engine to the trainer's weights. Colocated: the IPC path on
    the drained, sleeping engine. Split: the NCCL path, with the engine side
    driven over the workers' HTTP app so it shares one event loop with the
    generate route; the worker's Ray method for it runs on another thread,
    and the two racing on the engine core's ZMQ socket corrupted a frame and
    killed the core's input reader (D16)."""
    if handle.colocated_inference:
        await asyncio.to_thread(
            _refit_policy_generation,
            handle.policy,
            handle.policy_generation,
            True,
            handle.refit_memory_ratio,
        )
        return
    import ray
    from ..common.sampling.generation import reset_prefix_cache_over_http, update_weights_over_http

    # One collective: the trainer broadcasts while every leader receives.
    futures_train = handle.policy.broadcast_weights_for_collective()
    ok = await update_weights_over_http(handle, handle.http_pool)
    await asyncio.to_thread(ray.get, futures_train)
    if not all(ok):
        raise RuntimeError(f"vLLM leader(s) failed to load the broadcast weights: ok={ok}")
    # Unreferenced prefix blocks go now; blocks in use stay and the
    # per-version cache salt keeps new requests off them (019 Q17b).
    await reset_prefix_cache_over_http(handle, handle.http_pool)


async def _advance_weights(handle: NemoRLHandle) -> None:
    """After an optimizer step: refit the engine or defer under staleness_k,
    then bump weight_version. The bump comes AFTER the swap so a sample
    stamped during the swap claims the older version (a lower bound), never
    weights its prefill did not see (D16). The bump happens even if the
    swap fails: the trainer's weights did move."""
    new_version = handle.weight_version + 1
    try:
        if handle.policy_generation is not None and not handle.debug_train_only:
            # A4 staleness-k: refit only when the engine would exceed the
            # declared bound; otherwise (colocated) wake it with the stale
            # weights its level-1 sleep backed up. k=0 == refit every step.
            staleness = new_version - handle.generation_synced_version
            if staleness > handle.staleness_k:
                logger.info(
                    "Refitting policy generation for %s (engine v%d -> v%d)",
                    handle.model_id, handle.generation_synced_version, new_version,
                )
                await _refit(handle)
                handle.generation_synced_version = new_version
                if handle.colocated_inference:
                    handle.training_resident = False  # refit offloaded the policy
            else:
                logger.info(
                    "ver(S): refit deferred for %s — engine stays at v%d, "
                    "latest v%d (staleness %d <= k=%d)",
                    handle.model_id, handle.generation_synced_version,
                    new_version, staleness, handle.staleness_k,
                )
                await asyncio.to_thread(
                    _wake_generation_stale,
                    handle.policy,
                    handle.policy_generation,
                    handle.colocated_inference,
                )
                if handle.colocated_inference:
                    # the stale wake offloads the policy exactly like a refit does;
                    # without this the next step skips prepare_for_training and
                    # trains a CPU-resident model (G10 phase A, 2026-10-09)
                    handle.training_resident = False
    finally:
        handle.weight_version = new_version


# ---------------------------------------------------------------------------
# Internal helper functions (called via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _policy_load_checkpoint(policy, weights_path: str, optimizer_path: Optional[str]) -> None:
    """Policy exposes save_checkpoint but no load; fan the workers' load_checkpoint
    out the same way (optimizer_path None = weights only)."""
    import ray
    ray.get(policy.worker_group.run_all_workers_single_data(
        "load_checkpoint", weights_path=weights_path, optimizer_path=optimizer_path,
    ))

def _stage_foreign_adapter(local_path: str) -> str:
    """Return the weights_path to load, materializing an interchange adapter
    written by ANOTHER backend into the layout automodel's loader sniffs
    (<weights>/model/adapter_model.safetensors). No-op for our own saves."""
    weights_path = f"{local_path}/weights"
    stage_hf_adapter(local_path, f"{weights_path}/model")
    return weights_path


def _init_nemo_rl_components(
    config_dict: Dict[str, Any],
    checkpoint_path: Optional[str],
    debug_train_only: bool,
    colocated_inference: bool,
    refit_memory_ratio: float = 0.3,
):
    """
    Initialize NeMo RL Policy, VllmGeneration, clusters, tokenizer, and loss fn.

    Colocated: one cluster, VllmGeneration first (it claims GPU memory, then
    sleeps) and Policy on what is left. Split (specs/021): a train cluster
    and an inference cluster joined by one NCCL group for the refit.

    Returns (policy, policy_generation, train_cluster, inference_cluster,
    tokenizer, loss_fn, train_dp). Blocking — call via asyncio.to_thread().
    """
    import ray
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster

    cluster_config = config_dict["cluster"]

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    # Fail here with both numbers rather than at a placement-group timeout.
    # Ray's resource dict omits "GPU" on a GPU-less cluster, a real state.
    num_gpus = config_dict["num_gpus"]
    free_gpus = ray.available_resources().get("GPU", 0.0)
    if free_gpus < num_gpus:
        raise RuntimeError(
            f"create_model needs {num_gpus} GPU(s) but Ray has {free_gpus:g} free "
            f"of {ray.cluster_resources().get('GPU', 0.0):g}"
        )

    cluster = RayVirtualCluster(
        bundle_ct_per_node_list=cluster_config["bundle_ct_per_node_list"],
        num_gpus_per_node=cluster_config["num_gpus_per_node"],
        max_colocated_worker_groups=cluster_config["max_colocated_worker_groups"],
        name="tinker_train",
    )
    inference_cluster = None
    inference_cfg = cluster_config["inference"]
    if inference_cfg is not None and not debug_train_only:
        inference_cluster = RayVirtualCluster(
            bundle_ct_per_node_list=inference_cfg["bundle_ct_per_node_list"],
            num_gpus_per_node=inference_cfg["num_gpus_per_node"],
            max_colocated_worker_groups=1,
            name="tinker_infer",
        )

    try:
        return _build_components(
            config_dict, checkpoint_path, debug_train_only, colocated_inference,
            refit_memory_ratio, cluster, inference_cluster,
        )
    except BaseException:
        # A half-built model must not keep its placement groups: the next
        # create_model would see fewer free GPUs than the pod has.
        _release_clusters(inference_cluster, cluster)
        raise


def _last_line(error: Exception) -> str:
    """`error` in one line: its type and the last line of its message, which for a worker's
    error (a RayTaskError, whose message is the remote traceback) is the worker's own exception."""
    lines = str(error).strip().splitlines()
    return f"{type(error).__name__}: {lines[-1]}" if lines else type(error).__name__


async def _fail_model(handle: NemoRLHandle, reason: str, operation: str) -> ModelFailed:
    """Fail `handle`'s model for `reason`: record it on the handle, fail what waits in the model's
    scheduler and what is submitted later with ModelFailed, and release the workers. The caller is
    the model's training operation in progress and raises the error returned here."""
    handle.failure = reason
    handle.scheduler.fail(lambda: ModelFailed(reason, backend="nemo_rl", operation="schedule"))
    logger.error("NeMo RL model %s failed: %s", handle.model_id, reason)
    try:
        await _release_failed(handle)
    except BackendError:
        logger.exception("Could not release the workers of failed model %s; its delete tries again", handle.model_id)
    return ModelFailed(reason, backend="nemo_rl", operation=operation)


async def _release_failed(handle: NemoRLHandle) -> None:
    """Release the workers and placement groups of a failed model, once: a call that finds a
    release running waits for it, and one that finds it done does nothing."""
    async with handle._release_lock:
        if handle.torn_down:
            return
        try:
            await asyncio.to_thread(_force_release, handle)
        except Exception as e:
            raise BackendError(str(e), backend="nemo_rl", operation="delete_model", original_error=e) from e
        handle.torn_down = True
        logger.info("NeMo RL model %s: workers of the failed model released", handle.model_id)


def _force_release(handle: NemoRLHandle) -> None:
    """Kill the model's policy and generation workers without asking them to clean up (a worker of a
    failed model may be dead or mid-pass: `Policy.shutdown` calls each worker first), then remove the
    placement groups."""
    try:
        handle.policy.worker_group.shutdown(force=True)
        if handle.policy_generation is not None and handle.policy_generation is not handle.policy:
            handle.policy_generation.worker_group.shutdown(force=True)
    finally:
        _release_clusters(handle.inference_cluster, handle.cluster)


def _release_clusters(*clusters: Any) -> None:
    """Remove the clusters' placement groups (`RayVirtualCluster.shutdown`). Ray force-kills the actors
    placed in a removed group (`ray.util.remove_placement_group`), so the policy and vLLM workers go too."""
    for cluster in clusters:
        if cluster is not None:
            cluster.shutdown()


def _build_components(
    config_dict: Dict[str, Any],
    checkpoint_path: Optional[str],
    debug_train_only: bool,
    colocated_inference: bool,
    refit_memory_ratio: float,
    cluster: Any,
    inference_cluster: Any,
):
    import ray
    from nemo_rl.models.policy.lm_policy import Policy
    from nemo_rl.algorithms.utils import get_tokenizer
    from .losses import TinkerSumPGLoss

    policy_config = config_dict["policy"]
    loss_fn_config = config_dict["loss_fn"]

    # Load tokenizer (use NeMo RL's utility which sets pad_token_id if absent)
    model_name = policy_config["model_name"]
    tokenizer_config = {"name": model_name}
    tokenizer = get_tokenizer(tokenizer_config)

    loss_fn = TinkerSumPGLoss(loss_fn_config)

    policy_generation = None
    if not debug_train_only:
        generation_config = policy_config.get("generation")
        if generation_config and generation_config.get("backend") == "vllm":
            from nemo_rl.models.generation import configure_generation_config
            from nemo_rl.models.generation.vllm import VllmGeneration

            generation_config["model_name"] = model_name

            # Set stop_strings BEFORE configure_generation_config() so it sets
            # skip_tokenizer_init=False (vLLM needs the tokenizer for text matching).
            # Use stop_strings, not stop_token_ids: vLLM keeps stop strings in the
            # output (renderers need them for parse_response) but strips stop ids.
            stop_strs = set()
            for token_str in ["<|im_end|>", "<|eot_id|>", "<|end▁of▁sentence|>"]:
                if len(tokenizer.encode(token_str, add_special_tokens=False)) == 1:
                    stop_strs.add(token_str)
            if stop_strs:
                generation_config["stop_strings"] = list(stop_strs)
                logger.info("Set stop_strings from tokenizer: %s", list(stop_strs))

            # configure_generation_config derives skip_tokenizer_init from
            # stop_strings — do NOT override it manually.
            generation_config = configure_generation_config(generation_config, tokenizer)

            logger.info(
                "Initializing VllmGeneration (%s)...",
                "colocated" if colocated_inference else "own GPUs",
            )
            policy_generation = VllmGeneration(
                cluster=cluster if colocated_inference else inference_cluster,
                config=generation_config,
                name_prefix="tinker_vllm",
            )
            if colocated_inference:
                policy_generation.finish_generation()
            logger.info("VllmGeneration initialized successfully")

    # Create Policy (after vLLM in colocated mode — uses remaining GPU memory)
    weights_path = checkpoint_path if checkpoint_path else None
    policy = Policy(
        cluster=cluster,
        config=policy_config,
        tokenizer=tokenizer,
        name_prefix="tinker_policy",
        init_optimizer=True,
        weights_path=weights_path,
        init_reference_model=not debug_train_only,
    )

    # The one number sharding and padding agree on (specs/021).
    train_dp = policy.sharding_annotations.get_axis_size("data_parallel")

    # Prepare refit info — needed for weight sync between policy and generation
    if policy_generation is not None:
        if not colocated_inference:
            if inference_cluster is None:
                raise RuntimeError("split layout requested but the config carries no inference cluster")
            # One NCCL group over train ranks then inference ranks; both sides
            # join together (grpo.py setup order).
            ip, port = cluster.get_master_address_and_port()
            train_ws = cluster.world_size()
            world = train_ws + inference_cluster.world_size()
            logger.info("Initializing refit collective at %s:%d (world %d, train %d)", ip, port, world, train_ws)
            ray.get(
                policy.init_collective(ip, port, world, train_world_size=train_ws)
                + policy_generation.init_collective(ip, port, world, train_world_size=train_ws)
            )
        state_dict_info = policy.prepare_refit_info()
        policy_generation.prepare_refit_info(state_dict_info)
        logger.info("Refit info prepared for weight sync")

        # Do initial weight sync so generation has the correct weights
        logger.info("Performing initial weight sync (refit)...")
        _refit_policy_generation(policy, policy_generation, colocated_inference=colocated_inference,
                                 memory_ratio=refit_memory_ratio)
        logger.info("Initial weight sync complete")

    logger.info(
        "NeMo RL components initialized: model=%s, debug_train_only=%s, "
        "generation=%s, train_dp=%d",
        model_name, debug_train_only,
        type(policy_generation).__name__ if policy_generation else "None",
        train_dp,
    )

    return policy, policy_generation, cluster, inference_cluster, tokenizer, loss_fn, train_dp


def _concatenate_batches(data_buffer: List) -> Any:
    """Concatenate multiple BatchedDataDicts into one."""
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    if len(data_buffer) == 1:
        return data_buffer[0]

    return BatchedDataDict.from_batches(data_buffer)


def _refit_policy_generation(policy, policy_generation, colocated_inference: bool,
                             memory_ratio: float = 0.3):
    """
    Sync weights from training policy to inference engine (VllmGeneration).

    Follows the pattern from nemo_rl/algorithms/grpo.py:refit_policy_generation().
    """
    import ray

    if colocated_inference:
        policy.offload_before_refit()
        policy_generation.prepare_for_generation(tags=["weights"])

    try:
        if colocated_inference:
            # IPC ZMQ path for colocated inference
            buffer_size_bytes = int(policy.get_free_memory_bytes() * memory_ratio)

            futures_train = policy.stream_weights_via_ipc_zmq(
                buffer_size_bytes=buffer_size_bytes,
            )
            futures_inference = policy_generation.update_weights_via_ipc_zmq()
            ray.get(futures_train)
            ray.get(futures_inference)
        else:
            # Collective (NCCL) path for non-colocated inference
            futures_train = policy.broadcast_weights_for_collective()
            futures_inference = policy_generation.update_weights_from_collective()
            ray.get(futures_train)
            ray.get(futures_inference)
    except Exception as e:
        logger.error("Weight sync failed during refit: %s", e)
        raise

    if colocated_inference:
        policy.offload_after_refit()
        policy_generation.prepare_for_generation(tags=["kv_cache"])

    # The prefix cache holds blocks computed by the previous weights. vLLM
    # drops the unreferenced ones and refuses while any block is in use.
    # Colocated, a refit runs under the drain rule, so a refusal means a
    # request slipped past the drain. On the split layout requests are in
    # flight by design and the per-version cache salt keeps a new request
    # off the old blocks (D15 / D16); the refusal is expected under load.
    if not policy_generation.invalidate_kv_cache():
        if colocated_inference:
            raise RuntimeError(
                "vLLM refused to reset its prefix cache after the refit: "
                "a request was still in flight (drain violated)"
            )
        logger.info("prefix cache reset deferred: requests in flight; the version salt covers them")


def _wake_generation_stale(policy, policy_generation, colocated_inference: bool):
    """Restore generation WITHOUT streaming new weights: vLLM's level-1 sleep
    backed its weights up to CPU, so a plain wake restores what the engine held
    before it slept. Two callers: the A4 staleness-k skip after an optimizer
    step (stale by a declared bound), and generation after a forward-only pass
    (weights unchanged, so exactly current)."""
    if colocated_inference:
        policy.offload_after_refit()
        policy_generation.prepare_for_generation()


def _applied_grad_clip(max_grad_norm) -> float:
    """The clip the API sees: 0.0 (off) when the worker bound cannot bind."""
    from .loss_config import NO_GRAD_CLIP
    if max_grad_norm is None or float(max_grad_norm) >= NO_GRAD_CLIP:
        return 0.0
    return float(max_grad_norm)


def _warn_on_adam_mismatch(h: "NemoRLHandle", adam_params: Dict[str, Any]) -> None:
    """P4: compare client-requested Adam params against the applied config.

    Betas/eps/weight_decay/clip are baked into the optimizer at model creation;
    NeMo RL's worker only exposes set_learning_rate, so differing requests
    cannot be honored per-step without an upstream setter. Warn once per handle.
    """
    if h.adam_mismatch_warned:
        return
    kwargs = h.config["policy"]["optimizer"]["kwargs"]
    applied = {
        "beta1": kwargs["betas"][0],
        "beta2": kwargs["betas"][1],
        "eps": kwargs["eps"],
        "weight_decay": kwargs["weight_decay"],
        "grad_clip_norm": _applied_grad_clip(h.config["policy"]["max_grad_norm"]),
    }
    mismatches = {
        k: (v, applied[k]) for k, v in adam_params.items()
        if k in applied and v is not None and abs(float(v) - float(applied[k])) > 1e-12
    }
    if mismatches:
        logger.warning(
            "[P4] client AdamParams differ from applied optimizer config and "
            "CANNOT be applied per-step (requested vs applied): %s — fix at "
            "model creation (builder) or add an upstream NeMo RL setter.",
            mismatches,
        )
    h.adam_mismatch_warned = True


def _set_learning_rate(policy, learning_rate: float):
    """Set learning rate on the policy's optimizer via worker RPC."""
    import ray

    try:
        futures = policy.worker_group.run_all_workers_single_data(
            "set_learning_rate",
            learning_rate=learning_rate,
        )
        ray.get(futures)
        logger.info("Set learning rate to %s", learning_rate)
    except Exception as e:
        raise BackendError(
            f"could not set learning rate {learning_rate} on the workers: {e}",
            backend="nemo_rl", operation="apply_optimizer_step", original_error=e,
        ) from e


class _RefLogprobAccumulator:
    """Batch-accumulate frozen-reference logprob requests (BUG-015).

    Flush-window batching (PERF-002): concurrent compute_logprobs calls
    within a flush window are served by ONE get_reference_policy_logprobs
    pass. Single event loop => the
    drain-then-exit check under the lock is race-free.
    """

    def __init__(self, flush_interval_s: float = 0.05):
        self._flush_interval = flush_interval_s
        self._pending: List[Any] = []  # (prompt_tokens, future)
        self._lock = asyncio.Lock()
        self._flush_task: Optional[asyncio.Task] = None

    async def submit(self, backend, handle, prompt_tokens: List[int]):
        fut = asyncio.get_event_loop().create_future()
        async with self._lock:
            self._pending.append((prompt_tokens, fut))
            if self._flush_task is None or self._flush_task.done():
                self._flush_task = asyncio.create_task(
                    self._flush_loop(backend, handle)
                )
        return await fut

    async def _flush_loop(self, backend, handle):
        while True:
            await asyncio.sleep(self._flush_interval)
            async with self._lock:
                pending, self._pending = self._pending, []
            if not pending:
                return
            try:
                results = await backend._run_reference_logprobs(
                    handle, [p for p, _ in pending]
                )
                for (_, fut), lp in zip(pending, results):
                    if not fut.done():
                        fut.set_result(lp)
            except Exception as e:  # propagate to all waiters
                logger.exception("reference logprob batch failed")
                for _, fut in pending:
                    if not fut.done():
                        fut.set_exception(
                            BackendError(
                                str(e), backend="nemo_rl",
                                operation="reference_logprobs", original_error=e,
                            )
                        )
            async with self._lock:
                if not self._pending:
                    return


def _ensure_dyn_mb_budget(h: "NemoRLHandle", data) -> None:
    """Raise the dynamic-batching token budgets to admit this batch (A5).

    The builder sets a memory-sized base budget (default 8192 tokens);
    NeMo RL asserts every sample fits its micro-batch budget after
    sequence_length_round padding. Setting max(base, longest sample)
    before each train/logprob call keeps short-sequence packing bounded
    while a long sample degrades to its own micro-batch — the old MBS=1
    worst case — instead of a hard assert. Non-ratcheting: a long batch
    does not inflate the budget for later short batches.
    """
    policy = h.policy
    dyn = getattr(policy, "cfg", {}).get("dynamic_batching") if policy else None
    if not dyn or not dyn.get("enabled"):
        return
    lengths = data.get("input_lengths") if hasattr(data, "get") else None
    if lengths is None or len(lengths) == 0:
        return
    if h.dyn_mb_base <= 0:
        h.dyn_mb_base = int(dyn.get("train_mb_tokens", 0))
    rounded = -(-int(lengths.max()) // 64) * 64  # sequence_length_round
    budget = max(h.dyn_mb_base, rounded)
    for key in ("train_mb_tokens", "logprob_mb_tokens"):
        if dyn.get(key) != budget:
            logger.info(
                "dynamic batching %s: %s -> %d (longest sample %d, base %d)",
                key, dyn.get(key), budget, int(lengths.max()), h.dyn_mb_base,
            )
            dyn[key] = budget


def _maybe_pad_batch(batch, dp_size: int, mbs: int, image_preprocessor=None):
    """Pad batch to next multiple of mbs * dp_size.

    NeMo RL's shard_by_batch_size() asserts batch_size % dp_size == 0.
    Padding entries get sample_mask=0 so they don't affect loss computation.

    Logic duplicated from nemo_rl.algorithms.utils.maybe_pad_last_batch
    to avoid coupling TinkerCloud to NeMo RL internals.
    """
    import math
    import torch

    min_padding = (math.ceil(batch.size / (mbs * dp_size)) * mbs * dp_size) - batch.size
    if min_padding <= 0:
        return batch

    # Most fields pad by repeating the last sample (1D or 2D)
    for key in ("input_ids", "input_lengths", "token_mask",
                "advantages", "prev_logprobs", "generation_logprobs", "reference_policy_logprobs"):
        if key in batch:
            t = batch[key]
            batch[key] = torch.cat([t, t[-1:].expand(min_padding, *t.shape[1:])])

    # sample_mask is zero-padded so padded samples don't contribute to loss
    sm = batch["sample_mask"]
    batch["sample_mask"] = torch.cat([sm, torch.zeros(min_padding, dtype=sm.dtype, device=sm.device)])

    # Pad PackedTensor multimodal fields with None entries (VLM only)
    if image_preprocessor is not None:
        from nemo_rl.data.multimodal_utils import PackedTensor
        for key in image_preprocessor.multimodal_keys:
            if key in batch.data:
                batch[key] = PackedTensor(
                    batch[key].tensors + [None] * min_padding,
                    batch[key].dim_to_pack,
                )
    return batch


def _extract_loss_fn_outputs(curr_logprobs, batched_data, original_size: int):
    """Convert curr_logprobs [B, S-1] to per-sample loss_fn_outputs.

    Returns datum-aligned FULL-LENGTH logprobs (Miles parity): position p holds
    the logprob of target token x_p, length input_lengths[i]-1 == the wire
    tensor length (mask/logprobs/advantages). Do NOT mask-compress — the
    cookbook indexes these with a full-length action mask
    (rl/metrics.py compute_kl_sample_train).
    Only produces outputs for the first ``original_size`` samples (skips padding).

    Returns:
        List of dicts: [{"logprobs": {"data": [...], "shape": [N], "dtype": "float32"}}, ...]
    """
    input_lengths = batched_data.get("input_lengths") if hasattr(batched_data, "get") else None
    loss_fn_outputs = []

    for i in range(original_size):
        lp_i = curr_logprobs[i]  # [S_max-1], right-padded; real values in [:seq_len-1]

        if input_lengths is not None:
            lp_i = lp_i[: int(input_lengths[i]) - 1]
        response_lp = lp_i.cpu().tolist()

        loss_fn_outputs.append({
            "logprobs": {
                "data": response_lp,
                "shape": [len(response_lp)],
                "dtype": "float32",
            }
        })

    return loss_fn_outputs
