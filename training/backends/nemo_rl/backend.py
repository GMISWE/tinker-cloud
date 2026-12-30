"""
NeMo RL backend implementation.

Implements TrainingBackend on NeMo RL's split train API: the first forward_backward() of a step opens it
on the workers (begin_train_step), each forward_backward() runs train_microbatch and returns its datums'
logprobs and loss, and apply_optimizer_step() closes it (finish_train_step), then syncs the inference engine.
"""
import asyncio
import enum
import json
import logging
import math
import time
import weakref
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Coroutine, Dict, List, Optional, Union

import httpx

from ..base import BackendError, BackendHandle, ModelFailed, SampleRequestError, TrainingBackend
from ..common import gpu_memory
from ..common.errors import NonFiniteGradNorm
from ..common.lora import text_config
from ..common.scheduler import GroupScheduler, PassKey, one_at_a_time, pass_key
from ...utils.model_config import is_vlm_config, read_raw_hf_config
from ..objectives import classification_spec
from ..http_pool import HttpClientPool
from ...models.requests import Datum, OptimParams
from .config import NemoRLConfig
from ...core.loss_registry import clip_metrics, clip_thresholds
from ...checkpoints.interchange import export_hf_adapter, stage_hf_adapter


logger = logging.getLogger(__name__)


# The losses whose step loss is ClippedPGLossFn with the call's clip range.
_CLIPPED_LOSS_FNS = frozenset({"ppo", "cispo"})


def _set_event() -> asyncio.Event:
    event = asyncio.Event()
    event.set()
    return event


class GpuHolder(enum.Enum):
    """Who has the trainer's GPUs. Colocated, the engine and the trainer take turns on them; on the split
    layout the engine never holds them, and ENGINE says only that the trainer has not moved in yet."""

    ENGINE = "engine"     # the engine is awake (colocated), the policy is offloaded
    TRAINER = "trainer"   # the policy is resident in train mode, the colocated engine asleep


@dataclass
class NemoRLHandle(BackendHandle):
    """NeMo RL-specific runtime state."""

    policy: Any = None               # nemo_rl.models.policy.lm_policy.Policy
    policy_generation: Any = None    # SGLangGeneration or Policy (if colocated)
    cluster: Any = None              # RayVirtualCluster the trainer runs on
    inference_cluster: Any = None    # RayVirtualCluster vLLM runs on when not colocated (specs/021)
    train_dp: int = 1                # trainer data-parallel size, read back from the Policy
    sampler: str = "vllm"            # NEMORL_SAMPLER at create: the engine behind policy_generation
    vocab_size: Optional[int] = None  # the model's, set for the megatron sampler: a prompt's ids stay below it
    engine_dead: bool = False        # Megatron's engine was seen dead; the model's failure is on its way
    engine_failure: Optional["asyncio.Future[Any]"] = None   # the queued failure of a model whose engine died
    engine_checked_at: float = 0.0   # time.monotonic() of the last look at it from a sample
    http_pool: Any = None            # the backend's HttpClientPool (refit routes on the split, D16)
    config: Dict = field(default_factory=dict)   # Full config dict
    tokenizer: Any = None            # HuggingFace tokenizer
    loss_fn: Any = None              # TinkerSumPGLoss instance (RL)
    # The optimizer step in progress: open on the workers (forward_backward opens it, optim_step closes it), or
    # refused because one of its calls failed. Written only by operations on `scheduler`.
    step: Union[None, "OpenStep", "RefusedStep"] = None
    image_preprocessor: Any = None   # ImagePreprocessor (VLM only)
    colocated_inference: bool = True
    refit_memory_ratio: float = 0.3      # share of free GPU memory for the IPC refit buffer
    created_at: str = ""
    training_run_id: str = ""
    debug_train_only: bool = False   # NEMORL_DEBUG_TRAIN_ONLY at create
    gpus: GpuHolder = GpuHolder.ENGINE   # written only by _gpus_to_trainer and _gpus_to_engine
    draining: bool = False               # no new sample is admitted while the admitted ones are waited for
    in_flight_samples: int = 0           # samples admitted to the engine and not yet returned
    next_leader: int = 0                 # round-robin cursor over the DP-leader HTTP servers
    _samples_drained: asyncio.Event = field(default_factory=lambda: _set_event())  # set while in_flight_samples == 0
    ref_logprob_accumulator: Any = None  # Lazy _RefLogprobAccumulator (BUG-015)
    staleness_k: int = 0                 # Declared max sampler staleness (A4, specs/012)
    generation_synced_version: int = 0   # ver(S): weight version the inference engine holds
    reference_version: int = 0           # weight version of the workers' frozen reference; a load can move it
    dyn_mb_base: int = 0                 # Base dynamic-batching token budget (A5, specs/013)
    adam_mismatch_warned: bool = False   # the P4 AdamParams-mismatch warning fired once
    # Every operation on the model's workers, each alone, in arrival order: the training operations, and the
    # wake a sample asks for when it finds the engine asleep. Set by create_model, so a handle built
    # otherwise has none. It stays closed after the delete, for as long as the handle.
    scheduler: GroupScheduler = field(init=False, repr=False)
    torn_down: bool = False              # the model's workers and placement groups are released
    # One release of a failed model's workers at a time: its delete waits for the release the failure started.
    _release_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def admits_samples(self) -> bool:
        """The engine is up and serves: a sample may go to it at once."""
        if self.failure is not None or self.draining or self.engine_dead:
            return False
        return not self.colocated_inference or self.gpus is GpuHolder.ENGINE


class NemoRLBackend(TrainingBackend[NemoRLHandle]):
    config: NemoRLConfig
    # TinkerSumCELoss / TinkerSumPGLoss (cispo is its use_cispo); dro has no NeMo RL loss.
    SUPPORTED_LOSS_FNS = frozenset({"cross_entropy", "importance_sampling", *_CLIPPED_LOSS_FNS})
    SUPPORTED_OPTIMIZERS = frozenset({"adamw"})   # no Muon on this path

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
                    sampler=self.config.sampler,
                    vocab_size=text_config(raw_config)["vocab_size"] if self.config.sampler == "megatron" else None,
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
        """One train_microbatch of the model's open step: the gradients accumulate on the workers until
        apply_optimizer_step, and the result carries each datum's logprobs and the call's loss at once.
        The first call of a step opens it (_train_pass). The call runs on the model's scheduler, so calls
        reach the step each alone, in arrival order."""
        try:
            if data:
                # Convert before submitting: CPU-bound, so it overlaps a running pass
                batched_data = self.converter.forward_backward_to_backend(
                    data, loss_fn, handle.config, image_preprocessor=handle.image_preprocessor,
                )
                rows = await handle.scheduler.submit_pass(
                    pass_key(handle.model_id, "forward_backward", loss_fn, loss_fn_config), batched_data)
            else:
                # A normal GRPO condition (every advantage of the batch zero): nothing trains and no step opens.
                # Through the scheduler all the same: a deleted model refuses it with the closed error.
                await handle.scheduler.submit_barrier(_nothing)
                rows = StepRows(logprobs=[], loss=[], clamped=[], input_lengths=[])
            result = self.converter.backend_to_forward_backward_result(rows, data, loss_fn=loss_fn)
            if loss_fn in _CLIPPED_LOSS_FNS:
                result["metrics"].update(clip_metrics(clip_thresholds(loss_fn, loss_fn_config)))
            return result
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
        """Close the model's open step: finish_train_step on the workers (one optimizer update over every
        forward_backward of the step), then refit the engine and wake it. With no step open nothing trains.

        A step a failed forward_backward aborted (DTensor) is refused with that failure, and the refusal
        clears it. A step whose datums hold no valid token is refused and aborted before the finish: the
        worker's finish raises on it, and a raising finish fails the model. A finish that raises fails the
        model on both workers: the DTensor worker cannot tell the caller whether its optimizer stepped
        (its commit fence, raised before the step, stays up on any failure), and the Megatron worker
        stops mid-step. A norm that is not finite fails a Megatron model, which has no guard on its step;
        on DTensor it is refused by name: that worker took no step, so the weights and their version stay."""
        step = handle.step
        if isinstance(step, RefusedStep):
            handle.step = None
            raise BackendError(step.reason, backend="nemo_rl", operation="apply_optimizer_step")
        if step is None:
            logger.warning("apply_optimizer_step: no open step for %s — nothing trained", handle.model_id)
            return {"success": True, "grad_norm": 0.0, "learning_rates": [], "model_id": handle.model_id,
                    "metrics": {}, "loss_fn_outputs": []}
        try:
            if step.valid_tokens <= 0:
                await _drop_step(handle, "apply_optimizer_step")
                raise BackendError(
                    f"the optimizer step holds no valid token ({step.rows} rows, every weight 0): it was "
                    f"not taken and its forward_backward calls are dropped",
                    backend="nemo_rl", operation="apply_optimizer_step")
            try:
                _set_learning_rate(handle.policy, optim_params.learning_rate)
            except BackendError:
                await _drop_step(handle, "apply_optimizer_step")
                raise
            # betas/eps are fixed at creation by the builder; the worker
            # exposes no setter, so warn loudly if a client requests
            # different values.
            _warn_on_adam_mismatch(handle, optim_params.model_dump())
            await _gpus_to_trainer(handle, "apply_optimizer_step")   # a sample may have woken the engine
            try:
                grad_norm = await asyncio.to_thread(_finish_step, handle.policy)
            except Exception as e:
                raise await _fail_model(handle, _last_line(e), "apply_optimizer_step") from e
            handle.step = None
            if not math.isfinite(grad_norm):
                if handle.config["policy"]["megatron_cfg"]["enabled"]:
                    raise await _fail_model(
                        handle, f"finish_train_step returned grad norm {grad_norm}", "apply_optimizer_step")
                # The DTensor worker took no step on this norm: the weights and their version stay.
                await _gpus_to_engine(handle, "apply_optimizer_step")
                raise NonFiniteGradNorm(grad_norm)
            await _advance_weights(handle)
            return {
                "success": True,
                "grad_norm": grad_norm,
                "learning_rates": [],
                "model_id": handle.model_id,
                "metrics": {},   # the service copies grad_norm in; the loss came with each forward_backward
                "loss_fn_outputs": [],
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
        _refuse_with_step_open(handle, "update_inference_weights")
        if handle.policy_generation is not None:
            await _gpus_to_trainer(handle, "update_inference_weights")   # the refit streams from the GPUs
            await _gpus_to_engine(handle, "update_inference_weights", refit_to=handle.weight_version)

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
            # Optimizer state rides beside the weights so load_weights(optimizer=true)
            # can restore it; LoRA moments are small. The save reads the training
            # state: after a refit it is offloaded, and the Megatron worker's offload
            # frees its parameter buffers (megatron.core ParamAndGradBuffer.offload_to_cpu
            # resizes their storage to 0), so make it resident first, as forward() does
            # and as NeMo RL's GRPO loop does (prepare_for_training before save_checkpoint).
            await _gpus_to_trainer(handle, "save_checkpoint")
            # Not a final checkpoint: only the client knows when training ends, and the flag matters
            # only to a format that consolidates at the end, which the builder does not ask for.
            await asyncio.to_thread(
                handle.policy.save_checkpoint,
                weights_path=weights_path,
                optimizer_path=f"{local_path}/optimizer",
                is_final_checkpoint=False,
            )
            # The Automodel worker writes through an async checkpointer: the files are complete only
            # after this (Policy.save_checkpoint's docstring); the export below reads them.
            await asyncio.to_thread(handle.policy.finalize_async_save)

            # LoRA runs write the PEFT pair under <weights>/model; publish it
            # as the cross-backend interchange artifact (specs/007 §2.1).
            await asyncio.to_thread(
                export_hf_adapter, f"{weights_path}/model", local_path,
            )

            logger.info("NeMo RL checkpoint saved to %s (step %s)", local_path, step)

        except BackendError:
            raise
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
        policy workers, then sync to the inference engine. The loaded weights are a
        new weight version. In a model that has not trained since its reference was
        taken they are the new reference too: DPO from a checkpoint is scored against
        the checkpoint."""
        await handle.scheduler.submit_barrier(lambda: self._load_checkpoint(handle, root, optimizer))

    async def _load_checkpoint(self, handle: NemoRLHandle, root: Path, optimizer: bool) -> None:
        import os

        # the open step's gradients were taken at the weights this load would replace
        _refuse_with_step_open(handle, "load_checkpoint")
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
            handle.step = None   # a refused step trained on the weights this load replaced

            # No sample may span the load, on the split layout either.
            await _drain_samples(handle)
            untrained = handle.weight_version == handle.reference_version
            # After the drain: a running sample would count the engine as behind. Before the refit: no sample is
            # admitted until it is done.
            handle.weight_version += 1
            if untrained:   # at once: a sampler of the replaced weights must not be served the new reference
                handle.reference_version = handle.weight_version
            await _gpus_to_trainer(handle, "load_checkpoint", reloaded=True)
            if untrained and not handle.debug_train_only:   # a train-only model has no reference
                await _take_reference(handle)
            await _gpus_to_engine(handle, "load_checkpoint", refit_to=handle.weight_version)
            handle.draining = False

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
            # The open step's gradients go with the workers.
            if isinstance(handle.step, OpenStep):
                logger.warning("Deleting model %s with a step open (%d rows untrained)",
                               handle.model_id, handle.step.rows)
            handle.step = None

            # No sample may be mid-flight on an engine being torn down, and none is admitted after.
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
        """Sample over the engine's HTTP servers, vLLM's or Megatron's, one request per call.

        specs/019: rows complete independently of other samples, a cancelled
        sample aborts its own generation, and an engine error fails only its
        own sample.

        BUG-015: `pinned_version` is the weight version a snapshot sampler was
        created at. The live engine is refit to the current policy every
        optim step, so a pinned sampler's compute_logprobs must NOT be served
        from it once versions diverge. A sampler pinned at `reference_version`
        (DPO's frozen reference) is served from NeMo RL's built-in frozen
        reference model.
        """
        from ..common.sampling.generation import sample_over_http
        from ..common.sampling.megatron_client import MegatronGenerateClient
        from ..common.sampling.vllm_client import VllmGenerateClient

        # BUG-015 routing: version-pinned logprob reads
        if prompt_logprobs and pinned_version is not None and pinned_version != handle.weight_version:
            if pinned_version == handle.reference_version:
                if topk_prompt_logprobs or topk_sample_logprobs:
                    raise SampleRequestError(
                        f"top-k logprobs are not served from the frozen reference model (v{pinned_version} sampler)",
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
        if handle.sampler == "megatron":
            assert handle.vocab_size is not None   # create_model sets it for this sampler
            MegatronGenerateClient.refuse_unserved(
                prompt_tokens, sampling_params or {}, handle.vocab_size,
                topk_logprobs=max(topk_sample_logprobs, topk_prompt_logprobs), backend="nemo_rl")
        # Admitted to a ready engine and counted while it runs; a colocated
        # training op waits for the count to drain before it takes the engine.
        async with _sampling_slot(handle):
            # D16: the stamp is the engine version at submission. Colocated,
            # the engine cannot change while this sample is admitted, so it is
            # exact; on the split layout a refit may land mid-sequence, so it
            # is a lower bound (tokens come from this version or newer).
            served_v = handle.generation_synced_version
            request = sample_over_http(
                handle, self._http_pool, request_id, prompt_tokens, num_samples,
                sampling_params or {}, prompt_logprobs,
                topk_sample_logprobs=topk_sample_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
                client_class=MegatronGenerateClient if handle.sampler == "megatron" else VllmGenerateClient,
            )
            result = await (_while_engine_lives(handle, request) if handle.sampler == "megatron" else request)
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
        """Serve compute_logprobs from the frozen reference model.

        BUG-015 fix: DPO's reference sampler is a snapshot from before training;
        the policy workers hold those weights frozen, taken at create
        (init_reference_model=True) or by _take_reference, so we call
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
        """One batched frozen-reference logprob pass. It runs on the model's scheduler as forward() does,
        also inside an open step (the workers swap the reference weights in and out and leave the
        gradients alone), and like forward() it leaves the engine asleep for the next sample to wake."""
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

        out = await h.scheduler.submit_barrier(
            lambda: _logprob_pass(h, h.policy.get_reference_policy_logprobs, data))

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
        refusal fails that request alone. The open step's refusals (its cap, another loss, a failed step)
        run here, not before the submit: they read the step, which only the scheduler's worker touches."""
        if key.kind == "forward":
            return [await _logprob_pass(handle, handle.policy.get_logprobs, p) for p in payloads]
        return [await _train_pass(handle, key, p, self.config.step_row_cap) for p in payloads]

    async def close(self) -> None:
        for scheduler in list(self._schedulers):
            await scheduler.close("server shutdown")
        await self._http_pool.aclose()

    async def prepare_for_generation(self, handle: NemoRLHandle) -> None:
        """Wake the engine if a pass left it asleep."""
        if handle.policy_generation is None:
            raise BackendError(
                "generation engine not initialized (debug_train_only mode?)",
                backend="nemo_rl", operation="prepare_for_generation",
            )
        await _ensure_generation_ready(handle)


async def _nothing() -> None:
    pass


async def _logprob_pass(handle: NemoRLHandle, logprobs_of: Callable[[Any], Any], batch: Any) -> Any:
    """A read-only pass on the workers: `logprobs_of(batch)`. It leaves the GPUs with the trainer, so a
    later sample wakes the engine first (weights still in sync: that wake needs no refit)."""
    await _gpus_to_trainer(handle, "forward")
    _ensure_dyn_mb_budget(handle, batch)
    return await asyncio.to_thread(logprobs_of, batch)


@dataclass
class OpenStep:
    """A step open on the workers: its loss, fixed at begin_train_step, its row cap (the gbs it opened with), and
    what its forward_backward calls trained."""

    loss_fn_name: str
    loss_fn_config: Dict[str, float]
    row_cap: int
    rows: int = 0               # rows sent, padding included: the workers count them against the cap
    valid_tokens: float = 0.0   # the count the workers' finish divides by (_valid_tokens)


@dataclass(frozen=True)
class RefusedStep:
    """A step a failed forward_backward aborted on the workers (DTensor). `reason` refuses the rest of its
    forward_backward calls and its optim_step, which clears it."""

    reason: str


@dataclass
class StepRows:
    """One train_microbatch's row outputs and each row's input length, in the order of the rows sent; padding
    rows come last."""

    logprobs: List[Any]                # per row, [S_max - 1]
    loss: List[float]
    clamped: Optional[List[float]]     # per row; None under cross_entropy, which has no ratio to clamp
    input_lengths: List[int]


def _row_cap(h: NemoRLHandle, cap: int) -> int:
    """`cap` rounded down to the rows one dispatch aligns to (DP x MBS): begin_train_step refuses a gbs
    that is not a multiple of it."""
    mbs = h.config["policy"]["train_micro_batch_size"]
    align = h.train_dp * mbs
    if cap < align:
        raise BackendError(
            f"NEMORL_STEP_ROW_CAP={cap} is below one dispatch of {align} rows ({h.train_dp} data-parallel ranks "
            f"x micro-batch {mbs})", backend="nemo_rl", operation="forward_backward")
    return cap // align * align


def _valid_tokens(batch: Any) -> float:
    """The token count the DTensor worker's finish refuses at 0, counted as the losses' reduction counts it:
    the positions past 0 that carry a weight, in rows the sample mask keeps."""
    from .loss_config import weighted_tokens_per_row
    return float(weighted_tokens_per_row(batch).sum())


async def _train_pass(handle: NemoRLHandle, key: PassKey, batched_data: Any, row_cap: int) -> StepRows:
    """One forward_backward on the model's open step, opening it first when there is none. Refused before
    anything trains, the step left as it was: a step a failed call aborted, another loss than the step's, a
    call past the row cap."""
    loss_fn, loss_fn_config = key.loss_fn, dict(key.loss_fn_config)
    step = handle.step
    if isinstance(step, RefusedStep):
        raise BackendError(step.reason, backend="nemo_rl", operation="forward_backward")
    # One loss per step: begin_train_step fixes it on the workers.
    if step is not None and (step.loss_fn_name, step.loss_fn_config) != (loss_fn, loss_fn_config):
        raise BackendError(
            f"loss mismatch within one optimizer step: open step has {step.loss_fn_name!r} "
            f"{step.loss_fn_config}, new {loss_fn!r} {loss_fn_config}",
            backend="nemo_rl", operation="forward_backward")
    mbs = handle.config["policy"]["train_micro_batch_size"]
    batch = await asyncio.to_thread(_maybe_pad_batch, batched_data, handle.train_dp, mbs, handle.image_preprocessor)
    cap = _row_cap(handle, row_cap) if step is None else step.row_cap
    used = 0 if step is None else step.rows
    if used + batch.size > cap:
        raise BackendError(
            f"this forward_backward's {batch.size} rows (padded to DP x MBS) would take the open optimizer step "
            f"past its cap of {cap} rows (NEMORL_STEP_ROW_CAP); {used} rows are in it: send optim_step first",
            backend="nemo_rl", operation="forward_backward")
    loss = _step_loss_fn(handle, loss_fn, loss_fn_config) if step is None else None
    await _gpus_to_trainer(handle, "forward_backward")   # a sample may have woken the engine since the last pass
    try:
        if step is None:
            await asyncio.to_thread(_begin_step, handle.policy, loss, cap, mbs)
            step = handle.step = OpenStep(loss_fn, loss_fn_config, cap)
        _ensure_dyn_mb_budget(handle, batch)
        rows = await asyncio.to_thread(_train_microbatch, handle.policy, batch)
    except Exception as e:
        if handle.config["policy"]["megatron_cfg"]["enabled"]:
            raise await _fail_model(handle, _last_line(e), "forward_backward") from e
        # After a begin that raised too: a rank that recorded the step before another raised keeps it.
        reason = (f"a forward_backward of this optimizer step failed in the workers ({_last_line(e)}); the step "
                  f"was aborted and its gradients dropped: send optim_step to clear it")
        await _drop_step(handle, "forward_backward", RefusedStep(reason))
        raise BackendError(reason, backend="nemo_rl", operation="forward_backward") from e
    step.rows += batch.size
    step.valid_tokens += _valid_tokens(batch)
    return rows


async def _drop_step(handle: NemoRLHandle, operation: str, refused: Optional[RefusedStep] = None) -> None:
    """End the open step with no update: abort it on the workers, which drops its gradients, leave `refused`
    in its place, and give the GPUs back to the engine. An abort that raises fails the model: the workers'
    step state is then unknown."""
    try:
        await asyncio.to_thread(_abort_step, handle.policy)
    except Exception as e:
        raise await _fail_model(handle, f"abort_train_step failed: {_last_line(e)}", operation) from e
    handle.step = refused
    await _gpus_to_engine(handle, operation)


def _refuse_with_step_open(handle: NemoRLHandle, operation: str) -> None:
    """Refuse an operation that replaces the weights or refits the engine while a step is open: the step's
    gradients were taken at the weights it holds, and a refit offloads the policy the step trains on."""
    if isinstance(handle.step, OpenStep):
        raise BackendError(
            f"{operation} is refused while an optimizer step is open ({handle.step.rows} rows trained since the "
            f"last optim_step): send optim_step first", backend="nemo_rl", operation=operation)


def _begin_step(policy, loss_fn, gbs: int, mbs: int) -> None:
    import ray
    ray.get(policy.worker_group.run_all_workers_single_data("begin_train_step", loss_fn=loss_fn, gbs=gbs, mbs=mbs))


# An abort only drops gradients, but a rank runs it after its train_microbatch: one that waits in a collective
# for the rank that failed never gets there. Longer than the rest of a healthy rank's microbatch (hypothesis).
ABORT_TIMEOUT_S = 120.0


def _abort_step(policy) -> None:
    """abort_train_step on every worker; raises when one has not run it within ABORT_TIMEOUT_S."""
    import ray
    ray.get(policy.worker_group.run_all_workers_single_data("abort_train_step"), timeout=ABORT_TIMEOUT_S)


def _finish_step(policy) -> float:
    """finish_train_step on every worker; the step's gradient norm, read from the first worker as
    Policy.train reads it."""
    import ray
    results = ray.get(policy.worker_group.run_all_workers_single_data("finish_train_step"))
    return float(results[0]["grad_norm"])


def _train_microbatch(policy, batch) -> StepRows:
    """Shard `batch` over DP as Policy.train shards a step's batch, run train_microbatch on every worker and
    join the row outputs in `batch` order: dynamic batching sorts the rows by length before it shards them."""
    from nemo_rl.algorithms.loss.interfaces import CURR_LOGPROBS_KEY
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from .loss_config import ROW_CLAMPED, ROW_LOSS

    dp = policy.data_parallel_size
    if policy.use_dynamic_batches:
        policy.dynamic_batching_args["max_tokens_per_microbatch"] = policy.cfg["dynamic_batching"]["train_mb_tokens"]
        shards, sorted_indices = batch.shard_by_batch_size(dp, batch_size=batch.size,
                                                           dynamic_batching_args=policy.dynamic_batching_args)
    else:
        shards, sorted_indices = batch.shard_by_batch_size(dp, batch_size=batch.size), None
    futures = policy.worker_group.run_all_workers_sharded_data(
        "train_microbatch", data=shards, in_sharded_axes=["data_parallel"],
        replicate_on_axes=["context_parallel", "tensor_parallel", "pipeline_parallel"],
        output_is_replicated=["context_parallel", "tensor_parallel", "pipeline_parallel"])
    joined: Dict[str, List[Any]] = {}
    for shard_rows in policy.worker_group.get_all_worker_results(futures):   # one per DP rank, in rank order
        for name, rows in shard_rows.items():
            joined.setdefault(name, []).extend(rows)
    outputs = BatchedDataDict(joined)
    if sorted_indices is not None:
        outputs.reorder_data(sorted_indices)   # as Policy.get_logprobs undoes the same sort
    return StepRows(logprobs=outputs[CURR_LOGPROBS_KEY], loss=outputs[ROW_LOSS],
                    clamped=outputs[ROW_CLAMPED] if ROW_CLAMPED in outputs else None,
                    input_lengths=batch["input_lengths"].tolist())


def _step_loss_fn(h: NemoRLHandle, loss_fn: str, loss_fn_config: Dict[str, float]):
    """The loss object for this optimizer step. ppo and cispo always rebuild the
    pure-sum PG loss with the call's clip range (Tinker's per-loss defaults when
    the call sends none); h.loss_fn is the unclipped importance_sampling loss."""
    if loss_fn == "cross_entropy":
        # Pure-sum CE (Tinker contract), not NeMo RL's mean-normalized NLLLossFn
        # (BUG-015). Ships to Ray workers by reference (training is pip
        # install -e'd, so importable in the shared venv on server + workers).
        from .losses import TinkerSumCELoss
        return TinkerSumCELoss()
    if loss_fn in _CLIPPED_LOSS_FNS:
        from .losses import TinkerSumPGLoss
        low, high = clip_thresholds(loss_fn, loss_fn_config)
        return TinkerSumPGLoss({
            **h.config["loss_fn"],
            "ratio_clip_min": 1.0 - low,
            "ratio_clip_max": high - 1.0,
            # NeMo RL's CISPO: -A * sg(clip(r, 1 - ratio_clip_min, 1 + ratio_clip_max)) * logp
            "use_cispo": loss_fn == "cispo",
        })
    return h.loss_fn  # TinkerSumPGLoss (importance_sampling, bounds that cannot bind)


async def _ensure_generation_ready(handle: NemoRLHandle) -> None:
    """Return with the engine awake. One that sleeps (a pass took its GPUs) is woken by a barrier on the
    model's scheduler, in arrival order with the model's passes: a wake or refit beside a pass deadlocks,
    both calling the same Ray workers (BUG-010)."""
    if not handle.admits_samples:
        await handle.scheduler.submit_barrier(lambda: _wake_engine(handle))


async def _wake_engine(handle: NemoRLHandle) -> None:
    """Give the GPUs back to the engine for a sample. Runs on the model's scheduler. With no step open the
    engine wakes with the trainer's weights, refit only when it is behind them (a refit after a forward-only
    pass trips stale DTensor sharding). Inside an open step it wakes with the weights it holds and the
    step's gradients are kept; a sample that cannot have that is refused here, before anything moves."""
    if handle.admits_samples:   # an earlier sample's wake
        return
    behind = handle.weight_version - handle.generation_synced_version
    step = handle.step
    if not isinstance(step, OpenStep):
        await _gpus_to_engine(handle, "sample", refit_to=handle.weight_version if behind else None)
        return
    if behind > handle.staleness_k:
        raise BackendError(
            f"the engine is {behind} version(s) behind the trainer and cannot refit while an optimizer step is "
            f"open ({step.rows} rows trained since the last optim_step): send optim_step first",
            backend="nemo_rl", operation="sample")
    megatron_cfg = handle.config["policy"]["megatron_cfg"]
    if megatron_cfg["enabled"] and not megatron_cfg["peft"]["enabled"]:
        raise BackendError(
            "a sample inside an open optimizer step is not served by the Megatron worker without LoRA (the "
            "step's gradients, the size of the model, would stay on the GPU beside the engine): send "
            "optim_step first", backend="nemo_rl", operation="sample")
    await _gpus_to_engine(handle, "sample")


def _pause_megatron_step(policy, policy_generation) -> None:
    """Wake the engine inside a Megatron step. The worker's ordinary offload frees its gradient buffers, so
    it pauses the step instead: parameters and optimizer state to the CPU, gradients left on the GPU (the
    buffers hold trainable parameters only: adapter-sized with LoRA). prepare_for_training resumes it."""
    import ray
    ray.get(policy.worker_group.run_all_workers_single_data("pause_train_step_with_offloading"))
    _wake(policy_generation)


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
    """Admit one sample to an awake engine and count it while it runs. A pass that takes the engine
    (_drain_samples) waits for the count, so no sample reaches an engine that is being put to sleep."""
    await _register_sample(handle)
    try:
        yield
    finally:
        _uncount_sample(handle)


async def _register_sample(handle: NemoRLHandle) -> None:
    """Count one sample in flight on an awake engine. One that finds the engine asleep wakes it on the
    model's scheduler, in arrival order with the model's passes, and is counted in the same barrier, so
    the next pass waits for it. A sample cancelled while it waits is skipped by the scheduler; one
    cancelled while its wake runs is not counted, or gives its count back: a count with no sample behind
    it would keep every later pass waiting."""
    if handle.admits_samples:   # no await between the check and the count: a drain sees the sample
        _count_sample(handle)
        return
    gave_up = counted = False

    async def wake() -> None:
        nonlocal counted
        await _wake_engine(handle)
        if gave_up:   # the caller was cancelled during the wake
            return
        _count_sample(handle)
        counted = True

    try:
        await handle.scheduler.submit_barrier(wake)
    except asyncio.CancelledError:
        gave_up = True
        if counted:   # the wake ended just before the cancel reached this task
            _uncount_sample(handle)
        raise


def _count_sample(handle: NemoRLHandle) -> None:
    handle.in_flight_samples += 1
    handle._samples_drained.clear()


def _uncount_sample(handle: NemoRLHandle) -> None:
    handle.in_flight_samples -= 1
    if handle.in_flight_samples == 0:
        handle._samples_drained.set()


async def _drain_samples(handle: NemoRLHandle) -> None:
    """Stop admitting samples and wait for the admitted ones to return. The wait is bounded by the
    in-flight samples' own max_tokens, or by their cancel. The caller ends the drain (`draining`)."""
    handle.draining = True
    if handle.in_flight_samples:
        logger.info(
            "Waiting for %d in-flight sample(s) of %s before taking the engine",
            handle.in_flight_samples, handle.model_id,
        )
    await handle._samples_drained.wait()


MEGATRON_ENGINE_CHECK_S = 10.0   # how long a dead engine can go unseen by the samples in flight
# For an engine that dies inside a handover, which moves weights, gradients and optimizer state between the CPU and the
# GPU and, for a model with experts, refits the engine's copy. Not timed alone: in two runs of 180 steps of Qwen3-30B-A3B
# on four H100 (2026-12-25), no sampling or training phase, each with a handover in it, took more than 59 s.
MEGATRON_ENGINE_TIMEOUT_S = 300.0


ENGINE_DIED = "Megatron's engine has died; the log of its worker has the error that ended it"


def _dead_engine_ranks(policy) -> List[int]:
    """The policy workers whose Megatron engine has died: an error in it ends the thread it runs in, and leaves the
    worker alive. Rank 0's engine also owns the process that routes every request. The worker offers no method that tells. It answers between two of its calls, so not in a pass.
    `fn` goes by keyword: this process cannot import the worker's class, and Ray then gives a handle whose methods
    take keywords only."""
    import ray

    def lives(worker) -> bool:
        router = worker.dynamic_inference_engine.inference_coordinator_process   # None but on rank 0
        return worker._inference_thread.is_alive() and (router is None or router.is_alive())

    alive = ray.get([w.__ray_call__.remote(fn=lives)
                     for w in policy.worker_group.workers], timeout=MEGATRON_ENGINE_TIMEOUT_S)
    return [rank for rank, up in enumerate(alive) if not up]


async def _check_engine(handle: NemoRLHandle) -> None:
    """Raise when Megatron's engine has died on a worker, or a worker with it. The engine holds the GPUs, so no
    pass runs."""
    from ray.exceptions import RayError
    if not handle.engine_dead:
        try:
            dead = await asyncio.to_thread(_dead_engine_ranks, handle.policy)
        except RayError as e:   # a worker that is gone or does not answer
            dead = _last_line(e)
        if not dead:
            return
        logger.error("Megatron's engine of model %s died (ranks, or a worker's error): %s", handle.model_id, dead)
        handle.engine_dead = True
    raise RuntimeError(ENGINE_DIED)


def _fail_behind_the_queue(handle: NemoRLHandle) -> None:
    """Fail the model of a dead engine, in turn on its scheduler, once. The sample that calls this does not wait: a
    pass ahead in the queue may wait for that sample to return, and it then fails the model itself."""
    if handle.engine_failure is not None:
        return

    async def fail() -> None:
        raise await _fail_model(handle, ENGINE_DIED, "sample")

    handle.engine_failure = asyncio.ensure_future(handle.scheduler.submit_barrier(fail))
    handle.engine_failure.add_done_callback(lambda done: done.cancelled() or done.exception())   # raised by design


async def _check_engine_for_sample(handle: NemoRLHandle) -> None:
    try:
        await _check_engine(handle)
    except RuntimeError as e:
        _fail_behind_the_queue(handle)
        raise BackendError(str(e), backend="nemo_rl", operation="sample") from e


async def _while_engine_lives(handle: NemoRLHandle, request: Coroutine[Any, Any, Dict[str, Any]]) -> Dict[str, Any]:
    """The answer to `request`, a sample in flight on Megatron's engine. The engine's HTTP server outlives the
    engine and then never answers, so the wait looks at the engine too, once per interval for all samples."""
    task = asyncio.ensure_future(request)
    try:
        while not (await asyncio.wait({task}, timeout=MEGATRON_ENGINE_CHECK_S))[0]:
            if handle.engine_dead or time.monotonic() - handle.engine_checked_at >= MEGATRON_ENGINE_CHECK_S:
                handle.engine_checked_at = time.monotonic()
                await _check_engine_for_sample(handle)
        try:
            return task.result()
        except SampleRequestError:
            raise
        except BackendError:   # a server that went with its worker refuses the connection at once
            await _check_engine_for_sample(handle)
            raise
    finally:
        if not task.done():   # the request is closed, so its generation aborted, before the sample stops counting
            task.cancel()
            await asyncio.wait({task})


async def _call_engine(handle: NemoRLHandle, call, *args) -> None:
    """Run a blocking sleep or wake of a colocated engine. Sent to a Megatron engine that has died it never returns.
    This raises instead, and the caller fails the model, whose release kills the workers a call still waits for."""
    if handle.sampler != "megatron":
        await asyncio.to_thread(call, *args)
        return
    await _check_engine(handle)
    try:
        await asyncio.wait_for(asyncio.to_thread(call, *args), MEGATRON_ENGINE_TIMEOUT_S)
    except TimeoutError as e:
        raise RuntimeError(f"Megatron's engine did not answer within {MEGATRON_ENGINE_TIMEOUT_S:g} s; the log of its "
                           "worker may have the error that ended it") from e


async def _gpus_to_trainer(handle: NemoRLHandle, operation: str, reloaded: bool = False) -> None:
    """Give the GPUs to the trainer for an operation on the workers. Colocated: drain the samples, sleep the
    engine (vLLM neither queues nor rejects a request that arrives while it sleeps: it schedules it against
    offloaded weights), then make the policy resident. Split layout: the engine keeps serving; the
    policy moves in once. `reloaded`: a load may have put the policy's tensors on the CPU, so it moves in
    again.

    prepare_for_training() also resumes a step a sample's wake paused. It serves a forward too, not
    prepare_for_lp_inference(): that one moves the Megatron worker's grad buffers to the CPU, a round trip
    the next step pays back, and train and eval mode give the same logprobs (no dropout).

    A handover that raises, this one or _gpus_to_engine, fails the model: nothing then says what the GPUs
    hold, so neither a sample nor a pass may use them."""
    if handle.gpus is GpuHolder.TRAINER and not reloaded:
        return
    try:
        take_engine = (handle.gpus is GpuHolder.ENGINE and handle.colocated_inference
                       and handle.policy_generation is not None)
        if take_engine:
            await _drain_samples(handle)
            await _call_engine(handle, _sleep, handle.policy_generation)
        await asyncio.to_thread(handle.policy.prepare_for_training)
    except Exception as e:
        raise await _fail_model(handle, f"the trainer could not take the GPUs: {_last_line(e)}", operation) from e
    handle.gpus = GpuHolder.TRAINER
    if take_engine:   # a drain the caller started is the caller's to end
        handle.draining = False
        await _log_handover(handle, GpuHolder.TRAINER, operation, handle.weight_version)


async def _gpus_to_engine(handle: NemoRLHandle, operation: str, refit_to: Optional[int] = None) -> None:
    """Give the GPUs back to a colocated engine, refit with the trainer's weights, which are version
    `refit_to`, or without one with the weights it holds. On the split layout only the refit remains. An open step keeps its gradients: the DTensor worker holds
    them in `param.grad`, which its offload moves with the model; the Megatron worker pauses the step. A
    model with no engine leaves the GPUs with the trainer. A failure fails the model (_gpus_to_trainer)."""
    if handle.policy_generation is None:
        return
    try:
        if refit_to is not None:
            logger.info("Refitting policy generation for %s (engine v%d -> v%d)",
                        handle.model_id, handle.generation_synced_version, refit_to)
            await _refit(handle)
        elif handle.colocated_inference and handle.gpus is GpuHolder.TRAINER:
            pause = isinstance(handle.step, OpenStep) and handle.config["policy"]["megatron_cfg"]["enabled"]
            await _call_engine(handle, _pause_megatron_step if pause else _wake_generation_stale,
                               handle.policy, handle.policy_generation)
    except Exception as e:
        raise await _fail_model(handle, f"the engine could not take the GPUs: {_last_line(e)}", operation) from e
    if handle.colocated_inference and handle.gpus is GpuHolder.TRAINER:
        await _log_handover(handle, GpuHolder.ENGINE, operation,
                            handle.generation_synced_version if refit_to is None else refit_to)
    # no await from here to the caller's bump of weight_version: a sample admitted between them would be served
    # by a version newer than the latest
    if refit_to is not None:
        handle.generation_synced_version = refit_to
    if handle.colocated_inference:
        handle.gpus = GpuHolder.ENGINE


# The limit on a reading in a worker, and on the wait for the workers.
HELD_TIMEOUT_S = 10.0   # a reading took 7 to 13 ms over four workers, the first 117 ms (2026-12-26)


async def _log_handover(handle: NemoRLHandle, holder: GpuHolder, operation: str, weight_version: int) -> None:
    """One log line with what each trainer rank's GPU holds after the handover to `holder`, in GiB (`held_now` in
    `common/gpu_memory.py`). The engine's own part is a process of `processes`; Megatron's engine runs in the
    trainer's process. `weight_version` is of the weights `holder` has. The handover is done, so a reading that
    fails is an error in the log and not the model's."""
    from ray.exceptions import RayError
    try:
        ranks = await asyncio.to_thread(_held_by_rank, handle.policy)
    except RayError as e:
        logger.error("Model %s: what the GPUs hold after the handover to the %s could not be read: %s", handle.model_id,
                     holder.value, _last_line(e))
        return
    logger.info("GPU handover %s", json.dumps({
        "model_id": handle.model_id, "to": holder.value, "operation": operation,
        "weight_version": weight_version, "ranks_gib": ranks}))


def _held_by_rank(policy) -> List[Dict[str, Any]]:
    """`gpu_memory.held_now_within` of each policy worker. The Megatron worker sees every GPU of its node and uses
    the one of its LOCAL_RANK; the DTensor worker sees only its own. `fn` goes by keyword, as in `_dead_engine_ranks`."""
    import ray

    def held(worker) -> Dict[str, Any]:
        import os
        import torch
        return gpu_memory.held_now_within(
            HELD_TIMEOUT_S, int(os.environ["LOCAL_RANK"]) if torch.cuda.device_count() > 1 else 0)

    return ray.get([w.__ray_call__.remote(fn=held) for w in policy.worker_group.workers],
                   timeout=HELD_TIMEOUT_S)


async def _refit(handle: NemoRLHandle) -> None:
    """Sync the engine to the trainer's weights. Colocated: the IPC path on
    the drained, sleeping engine. Split: the NCCL path, with the engine side
    driven over the workers' HTTP app so it shares one event loop with the
    generate route; the worker's Ray method for it runs on another thread,
    and the two racing on the engine core's ZMQ socket corrupted a frame and
    killed the core's input reader (D16)."""
    if handle.colocated_inference:
        if handle.sampler == "megatron":
            await _call_engine(handle, _wake_on_trained_weights, handle.policy, handle.policy_generation)
            return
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

    await asyncio.to_thread(handle.policy.sync_params_before_refit)
    # One collective: the trainer broadcasts while every leader receives.
    futures_train = handle.policy.broadcast_weights_for_collective()
    ok = await update_weights_over_http(handle, handle.http_pool)
    await asyncio.to_thread(ray.get, futures_train)
    if not all(ok):
        raise RuntimeError(f"vLLM leader(s) failed to load the broadcast weights: ok={ok}")
    # Unreferenced prefix blocks go now; blocks in use stay and the
    # per-version cache salt keeps new requests off them (019 Q17b).
    await reset_prefix_cache_over_http(handle, handle.http_pool)


async def _take_reference(handle: NemoRLHandle) -> None:
    """Make the trainer's weights the workers' frozen reference. A failure fails the model: a worker may have no
    reference left, and the next prompt logprobs of a sampler pinned at it would need one."""
    try:
        await asyncio.to_thread(_copy_weights_to_reference, handle.policy)
    except Exception as e:
        raise await _fail_model(
            handle, f"the frozen reference could not be taken: {_last_line(e)}", "load_checkpoint") from e


def _copy_weights_to_reference(policy) -> None:
    """The copy the Automodel worker makes at create, which it offers no method for. The Megatron worker refuses a
    load, so none gets here. `fn` goes by keyword, as in `_dead_engine_ranks`."""
    import ray

    def copy(worker) -> None:
        from nemo_rl.models.automodel.setup import setup_reference_model_state

        worker.reference_model_state_dict = None   # the old copy goes first: a full fine-tune's is the whole model
        worker.reference_model_state_dict = setup_reference_model_state(worker.model, lora_enabled=worker.lora_enabled)

    ray.get([w.__ray_call__.remote(fn=copy) for w in policy.worker_group.workers])


async def _advance_weights(handle: NemoRLHandle) -> None:
    """After an optimizer step: refit the engine or defer under staleness_k,
    then bump weight_version. The bump comes AFTER the swap so a sample
    stamped during the swap claims the older version (a lower bound), never
    weights its prefill did not see."""
    new_version = handle.weight_version + 1
    # A4 staleness-k: refit only when the engine would exceed the declared bound; otherwise it
    # wakes with the stale weights its level-1 sleep backed up. k=0 == refit every step.
    refit = new_version - handle.generation_synced_version > handle.staleness_k
    if not refit:
        logger.info("ver(S): refit deferred for %s — engine stays at v%d, latest v%d (k=%d)", handle.model_id,
                    handle.generation_synced_version, new_version, handle.staleness_k)
    await _gpus_to_engine(handle, "apply_optimizer_step", refit_to=new_version if refit else None)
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

    if not debug_train_only and config_dict["policy"]["generation"]["backend"] == "megatron":
        from nemo_rl.models.megatron.zero_train_gen_mismatch import validate_zero_train_gen_kl

        # the workers check this too, once the GPUs are taken; here a layout it refuses fails at once, by name
        validate_zero_train_gen_kl(config_dict["policy"], check_environment=False)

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
    """Fail `handle`'s model for `reason`: record it on the handle, which admits no sample from then on,
    fail what waits in the model's scheduler and what is submitted later with ModelFailed, and release the
    workers. The caller is the operation in progress on that scheduler and raises the error returned here.
    The open step goes with the workers."""
    handle.failure = reason
    handle.step = None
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
                _sleep(policy_generation)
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

    if policy_config["automodel_cfg"]["enabled"]:
        # The worker's own check of a mixture-of-experts model: with a router auxiliary loss, or a router
        # bias update under dynamic batching, every train step would be refused. Here the create is.
        ray.get(policy.worker_group.run_all_workers_single_data("validate_sc_moe_gates"))

    # The one number sharding and padding agree on (specs/021).
    train_dp = policy.sharding_annotations.get_axis_size("data_parallel")

    if not debug_train_only and policy_config["generation"]["backend"] == "megatron":
        from nemo_rl.models.generation.megatron.megatron_generation import MegatronGeneration

        # The engine runs in the policy's workers and starts here, awake, with the policy's weights.
        policy_generation = MegatronGeneration(config=policy_config, tokenizer=tokenizer, policy=policy)
    # Prepare refit info — needed for weight sync between policy and generation
    elif policy_generation is not None:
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


def _refit_policy_generation(policy, policy_generation, colocated_inference: bool,
                             memory_ratio: float = 0.3):
    """
    Sync weights from training policy to inference engine (VllmGeneration).

    Follows the pattern from nemo_rl/algorithms/grpo.py:refit_policy_generation().
    """
    import ray

    # With overlap_param_gather the Megatron optimizer leaves its all-gather to the next training
    # forward: until then a rank holds the new values of its own shard only, and the export reads them.
    policy.sync_params_before_refit()
    if colocated_inference:
        policy.offload_before_refit()
        _wake(policy_generation, tags=["weights"])

    try:
        if colocated_inference:
            # IPC ZMQ path for colocated inference
            buffer_size_bytes = int(policy.get_free_memory_bytes() * memory_ratio)

            futures_train = policy.stream_weights_via_ipc_zmq(
                buffer_size_bytes=buffer_size_bytes,
            )
            futures_inference = policy_generation.update_weights_via_ipc_zmq()
        else:
            # Collective (NCCL) path for non-colocated inference
            futures_train = policy.broadcast_weights_for_collective()
            futures_inference = policy_generation.update_weights_from_collective()
        ray.get(futures_train)
        # an engine worker that did not load the weights returns False; ranks that own no engine, None
        loaded = ray.get(futures_inference)
        if not all(ok for ok in loaded if ok is not None):
            raise RuntimeError(f"vLLM worker(s) failed to load the trainer's weights: ok={loaded}")
    except Exception as e:
        logger.error("Weight sync failed during refit: %s", e)
        raise

    if colocated_inference:
        policy.offload_after_refit()
        _wake(policy_generation, tags=["kv_cache"])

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


def _sleep(policy_generation) -> None:
    """VllmGeneration reports a failed sleep or wake by returning False."""
    if not policy_generation.finish_generation():
        raise RuntimeError("the vLLM engine did not go to sleep (its workers' log has the cause)")


def _wake(policy_generation, **tags) -> None:
    if not policy_generation.prepare_for_generation(**tags):
        raise RuntimeError("the engine did not wake (its workers' log has the cause)")


def _wake_on_trained_weights(policy, policy_generation) -> None:
    """The Megatron engine serves the policy's own parameters, or copies them as it wakes."""
    policy.offload_before_refit()
    _wake(policy_generation)


def _wake_generation_stale(policy, policy_generation) -> None:
    """Restore a colocated engine WITHOUT streaming new weights: vLLM's level-1 sleep
    backed its weights up to CPU, so a plain wake restores what the engine held
    before it slept."""
    policy.offload_after_refit()
    _wake(policy_generation)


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
