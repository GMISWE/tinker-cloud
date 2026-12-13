"""
The TorchTitan backend: full-weight supervised training on TorchTitan's TrainingEngine, one training
group of FSDP ranks per model (group.py), every Tinker primitive run when it is called.

A model's requests reach its ranks through the model's scheduler. A pass coalesces with the
consecutive same-key passes behind it while every rank's share stays within `pass_tokens`; a barrier
(optimizer step, save, load) runs alone. The loss is a per-token sum, so a coalesced pass's gradient
is the sum of the separate ones, to bfloat16 noise (tests/gpu/test_torchtitan_worker.py). One pass
is: convert each request (validated alone, so a bad request fails alone) -> one microbatch per rank
-> every rank runs it -> the log-probabilities are cut back per request and datum (converter.py).

Not served: LoRA, sampling, any loss but cross_entropy. A request above `pass_tokens` on a rank is
refused: a pass is one microbatch per rank.

Checkpoints: `<root>/torchtitan/`, written by torch.distributed.checkpoint, holds the weights and the
AdamW state, as a barrier on the model. A load restores the optimizer state only when asked, and
refuses a checkpoint of another base model before a rank reads it.

Faults: any failure inside a rank call fails the model (ModelFailed). Its ranks are released, the
queued requests fail, and the handle carries the cause; the model can only be deleted. So what a
request can get wrong is refused before the ranks: a token outside the vocabulary, a weight that is
not finite, a datum longer than the context, an optimizer step with no gradient kept. A loss or
gradient norm that is not finite on finite inputs is not caught: the engine asserts on the GPU (torchtitan/components/optim/optim.py, _update), which is a
rank fault.
"""
import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

from ...models.requests import AdamParams, Datum, LoraConfig, OptimParams
from ...utils.model_config import model_context_length, read_raw_hf_config
from ..base import BackendError, BackendHandle, ModelFailed, TrainingBackend, UnsupportedFeatureError
from ..common.scheduler import Admit, GroupScheduler, Op, Pass, PassKey, Run, pass_key
from ..objectives import classification_spec
from .config import BACKEND, TorchtitanConfig
from .converter import LOSS_FN, RequestRows, convert_request, pack, per_request, rank_tokens
from ..common.rank_group import sweep_named
from .group import NAME_PREFIX, RankGroup

logger = logging.getLogger(__name__)

CHECKPOINT_DIRNAME = "torchtitan"
# Beside the ranks' files in a checkpoint: the base model it was saved from. A load reads it before
# any rank does, so another model's checkpoint is refused instead of failing on the ranks.
MODEL_FILE = "base_model.json"
# Hugging Face name -> the flavor of torchtitan.models.qwen3 that builds its architecture. TorchTitan
# has no function from a config.json to a model config, so a model is served once its row is here.
FLAVORS = {
    "Qwen/Qwen3-0.6B": "0.6B",
    "Qwen/Qwen3-0.6B-Base": "0.6B",
    "Qwen/Qwen3-1.7B": "1.7B",
    "Qwen/Qwen3-1.7B-Base": "1.7B",
}


@dataclass
class TorchtitanHandle(BackendHandle):
    backend_type: str = BACKEND
    ranks: Any = None        # RankGroup, or a stand-in with the same coroutines
    scheduler: Any = None    # GroupScheduler of the model's ranks
    vocab_size: int = 0
    gradient_kept: bool = False   # a forward_backward ran since the last optimizer step


class TorchtitanBackend(TrainingBackend[TorchtitanHandle]):
    needs_ray = True
    config: TorchtitanConfig
    SUPPORTED_LOSS_FNS = frozenset({LOSS_FN})
    SUPPORTED_OPTIMIZERS = frozenset({"adamw"})
    SUPPORTED_SAMPLER_KINDS = frozenset()   # no sampler: a sampler save is refused, not answered with a session

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        super().__init__(overrides)
        self.config = TorchtitanConfig.from_env(overrides)
        self._tasks: set = set()
        self._swept = False

    # --- lifecycle -------------------------------------------------------
    async def create_model(
        self, model_id: str, request_id: str, base_model: str, num_gpus: int,
        lora_config: Optional[Dict[str, Any]] = None, parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None, rollout_config: Optional[Dict[str, Any]] = None,
        native_root: Optional[Path] = None, *, optimizer: str,
    ) -> TorchtitanHandle:
        if parallelism is not None:
            raise UnsupportedFeatureError("parallelism_config", backend=BACKEND,
                                          suggestion="a model's rank count is the server's TORCHTITAN_TRAIN_GPUS")
        # no lora_config, or one of rank 0, asks for full weights
        if lora_config is not None and LoraConfig.model_validate(lora_config).rank > 0:
            raise BackendError("LoRA is not served by this build: create the model with rank 0 (full weights)",
                               backend=BACKEND, operation="create_model")
        if base_model not in FLAVORS:
            raise BackendError(f"base model {base_model!r} is not served; served: {', '.join(FLAVORS)}",
                               backend=BACKEND, operation="create_model")
        raw = await asyncio.to_thread(read_raw_hf_config, base_model)
        classification = classification_spec(raw)
        if classification is not None:
            raise BackendError(
                f"the {BACKEND} backend is language-modeling only; {base_model!r} declares a "
                f"{classification.objective.value} head", backend=BACKEND, operation="create_model")
        context_length = model_context_length(raw)
        vocab_size = raw["vocab_size"]

        if not self._swept:   # before this backend's first actor: an earlier server's leftovers hold GPUs
            found = sweep_named(NAME_PREFIX)
            if found:
                logger.warning("swept %d leftover rank actors and placement groups", found)
            self._swept = True
        ranks = RankGroup(model_id)
        logger.info("[%s] starting model %s: %s, %d ranks", request_id, model_id, base_model, self.config.train_gpus)
        await ranks.start(base_model, FLAVORS[base_model], context_length, self.config)   # releases its own on failure
        handle = TorchtitanHandle(model_id=model_id, context_length=context_length, hf_path=base_model, ranks=ranks,
                                  vocab_size=vocab_size)
        handle.scheduler = GroupScheduler(
            model_id, self._admit, lambda key, payloads: self._run_pass(handle, key, payloads), BACKEND)
        return handle

    async def delete_model(self, handle: TorchtitanHandle) -> None:
        try:
            await handle.scheduler.close(f"model {handle.model_id} was deleted")
        finally:   # a delete cancelled while a pass runs still frees the GPUs
            await asyncio.shield(handle.ranks.stop())

    # --- training --------------------------------------------------------
    async def forward(self, handle: TorchtitanHandle, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        return await self._submit(handle, "forward", data, loss_fn, loss_fn_config)

    async def forward_backward(self, handle: TorchtitanHandle, data: List[Datum], loss_fn: str,
                               loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        return await self._submit(handle, "forward_backward", data, loss_fn, loss_fn_config)

    async def get_logprobs(self, handle: TorchtitanHandle, data: List[Datum]) -> List[Any]:
        result = await self.forward(handle, data, LOSS_FN)
        return [out["logprobs"]["data"] for out in result["loss_fn_outputs"]]

    async def _submit(self, handle: TorchtitanHandle, kind: str, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]]) -> Dict[str, Any]:
        # No await before submit_pass: a model's requests enter its queue in the order they arrive.
        # The conversion is bounded by the pass limit, which a longer request fails below.
        try:
            rows = convert_request(data, loss_fn, handle.vocab_size)
        except ValueError as e:
            raise BackendError(str(e), backend=BACKEND, operation=kind) from e
        assert handle.context_length is not None
        if rows.longest() > handle.context_length:
            raise BackendError(f"a datum of {rows.longest()} tokens is longer than the model's context of "
                               f"{handle.context_length}", backend=BACKEND, operation=kind)
        needed = rank_tokens([rows], self.config.train_gpus)
        if needed > self.config.pass_tokens:
            raise BackendError(
                f"the request puts {needed} tokens on one rank, above the server's TORCHTITAN_PASS_TOKENS "
                f"{self.config.pass_tokens}: send it in smaller requests", backend=BACKEND, operation=kind)
        return await handle.scheduler.submit_pass(pass_key(handle.model_id, kind, loss_fn, loss_fn_config), rows)

    def _admit(self, run: Run, nxt: Op) -> Admit:
        """Consecutive passes of one key coalesce while every rank's share fits `pass_tokens`."""
        if not isinstance(nxt, Pass) or nxt.key != run.passes[0].key:
            return Admit.END
        together = [p.payload for p in run.passes] + [nxt.payload]
        return Admit.JOIN if rank_tokens(together, self.config.train_gpus) <= self.config.pass_tokens else Admit.END

    async def _run_pass(self, handle: TorchtitanHandle, pk: PassKey, payloads: List[RequestRows]) -> List[Dict[str, Any]]:
        """The scheduler's run_pass: one coalesced pass on every rank, one result per request."""
        assert handle.context_length is not None
        packed = await asyncio.to_thread(pack, payloads, self.config.train_gpus, handle.context_length)
        if pk.kind == "forward_backward":
            call = handle.ranks.forward_backward(packed.microbatches, packed.tokens)
        elif pk.kind == "forward":
            call = handle.ranks.forward(packed.microbatches)
        else:
            raise AssertionError(f"a pass of kind {pk.kind!r}")
        try:
            logprobs = await call
        except Exception as e:
            raise self._failed(handle, pk.kind, e) from e
        handle.gradient_kept = handle.gradient_kept or pk.kind == "forward_backward"
        return per_request(packed, logprobs)

    async def apply_optimizer_step(self, handle: TorchtitanHandle, optim_params: OptimParams) -> Dict[str, Any]:
        assert isinstance(optim_params, AdamParams), "the service refuses a family outside SUPPORTED_OPTIMIZERS"

        async def step() -> Dict[str, Any]:
            if not handle.gradient_kept:   # refused here: on the ranks it would be a fault, and fail the model
                raise BackendError("no gradients to step: no forward_backward ran since the last optimizer step",
                                   backend=BACKEND, operation="apply_optimizer_step")
            try:
                norm = await handle.ranks.optim_step(optim_params)
            except Exception as e:
                raise self._failed(handle, "apply_optimizer_step", e) from e
            handle.gradient_kept = False
            handle.weight_version += 1
            return {"grad_norm": norm, "weight_version": handle.weight_version, "metrics": {}}

        return await handle.scheduler.submit_barrier(step)

    def _failed(self, handle: TorchtitanHandle, operation: str, error: Exception) -> ModelFailed:
        """Fail the model for a rank's `error`, from inside the model's operation in progress: the
        handle carries the reason, what waits in the scheduler and what comes later fails with it,
        and the ranks are released by a task of this backend's (a rank may be stuck in a collective,
        so nothing waits for it). The caller raises the error returned here."""
        reason = f"{operation} failed on a rank: {error!r}"
        handle.failure = reason
        handle.scheduler.fail(lambda: ModelFailed(reason, backend=BACKEND, operation="schedule"))
        logger.error("model %s failed: %s", handle.model_id, reason)
        task = asyncio.create_task(handle.ranks.stop())
        self._tasks.add(task)
        task.add_done_callback(self._released)
        return ModelFailed(reason, backend=BACKEND, operation=operation)

    def _released(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("a failed model's ranks were not released; its delete tries again", exc_info=task.exception())

    # --- checkpoints ------------------------------------------------------
    async def save_checkpoint(self, handle: TorchtitanHandle, root: Path, step: Optional[int] = None,
                              persist: bool = True) -> None:
        """The ranks write the weights and the optimizer state under `<root>/torchtitan`, then the
        base model's name is written beside them. An ephemeral sampler save writes nothing: this
        backend serves no sampler."""
        if not persist:
            return

        target = root / CHECKPOINT_DIRNAME

        def not_written(e: OSError) -> BackendError:   # the ranks are sound; this save is not a checkpoint
            return BackendError(f"could not write {CHECKPOINT_DIRNAME}/ under {root}: {e}",
                                backend=BACKEND, operation="save_checkpoint", original_error=e)

        def prepare() -> None:
            """The directory exists and is writable, and holds no MODEL_FILE: that file says a save
            completed, and an earlier save's would say it of this one."""
            target.mkdir(parents=True, exist_ok=True)
            (target / MODEL_FILE).unlink(missing_ok=True)
            probe = target / ".writable"
            probe.touch()
            probe.unlink()

        async def save() -> None:
            try:
                await asyncio.to_thread(prepare)
            except OSError as e:
                raise not_written(e) from e
            try:
                await handle.ranks.save(target)
            except Exception as e:
                raise self._failed(handle, "save_checkpoint", e) from e
            try:
                await asyncio.to_thread((target / MODEL_FILE).write_text, json.dumps({"base_model": handle.hf_path}))
            except OSError as e:
                raise not_written(e) from e

        await handle.scheduler.submit_barrier(save)

    async def load_checkpoint(self, handle: TorchtitanHandle, root: Path, optimizer: bool = False) -> None:
        path = root / CHECKPOINT_DIRNAME
        if not await asyncio.to_thread(path.is_dir):
            raise BackendError(f"checkpoint {root} holds no {CHECKPOINT_DIRNAME}/ directory: it was not written "
                               f"by the {BACKEND} backend", backend=BACKEND, operation="load_checkpoint")
        try:
            saved_from = json.loads(await asyncio.to_thread((path / MODEL_FILE).read_text))["base_model"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise BackendError(f"checkpoint {root} has no readable {CHECKPOINT_DIRNAME}/{MODEL_FILE}: the save "
                               f"did not complete ({e!r})", backend=BACKEND, operation="load_checkpoint") from e
        if saved_from != handle.hf_path:
            raise BackendError(f"checkpoint {root} was saved from {saved_from!r}, and this model is {handle.hf_path!r}",
                               backend=BACKEND, operation="load_checkpoint")

        async def load() -> None:
            try:
                await handle.ranks.load(path, optimizer)
            except Exception as e:
                raise self._failed(handle, "load_checkpoint", e) from e
            handle.weight_version += 1

        await handle.scheduler.submit_barrier(load)

    # --- sampling (not served) ---------------------------------------------
    async def sample(self, handle: TorchtitanHandle, *args: Any, **kwargs: Any) -> NoReturn:
        raise UnsupportedFeatureError("sampling", backend=BACKEND)

    async def prepare_for_generation(self, handle: TorchtitanHandle) -> NoReturn:
        raise UnsupportedFeatureError("sampling", backend=BACKEND)

    async def update_inference_weights(self, handle: TorchtitanHandle) -> None:
        """No inference engine holds the weights."""
