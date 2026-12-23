"""
FakeBackend — a deterministic, in-process TrainingBackend with no GPU and no Ray.

It exists so the HTTP/session/futures/checkpoint protocol above the backends
can be exercised by the real `tinker` SDK in CI. Every observable is a pure
function of the inputs:

- logprobs[i] = -(token_i % 7) / 7, one per model_input token
- loss:sum    = minus the sum of those logprobs over the call's datums, whatever the
                loss function and the datums' weights or advantages
- top-k at a position with token t: rank 0 is t itself at its logprob, rank j
  for j > 0 is token (t + j) % 1000 at logprob - j / 2 (see topk_for)
- grad_norm   = number of optimizer steps taken on the model (1-based)
- sample      = tokens derived from (prompt, seed, sample index); the same
                seed always yields the same tokens
- weights     = a scalar `w` advanced by lr * nonempty pending microbatches per step,
                so a save/load round trip is checkable

A model's training operations run on its own GroupScheduler (common/scheduler.py), one at a
time in arrival order, as on nemo_rl: forward and forward_backward as passes; the optimizer
step, the weight sync, a persisting save, a load and the delete as barriers. Sampling runs
beside them, as on nemo_rl and verl.

Set FAKE_BACKEND_TRACE=<path> to append one JSON line per backend call
({"op", "model_id", ...args}) — tests read this instead of poking internals.
Set FAKE_BACKEND_GATE=<dir> to hold a model's create while <dir>/<model_id>.hold
exists, fail it when <dir>/<model_id>.fail exists, fail a checkpoint load into it
when <dir>/<model_id>.load.fail exists, fail a forward of it when
<dir>/<model_id>.forward.fail exists, hold its forward_backward while
<dir>/<model_id>.fb.hold exists, hold its delete while <dir>/<model_id>.delete.hold exists, hold a
sample of it while <dir>/<model_id>.sample.hold exists, and fail the model itself (ModelFailed, as
a backend whose workers are gone) at an optimizer step while <dir>/<model_id>.step.fail_model exists.
"""
import asyncio
import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..base import BackendError, BackendHandle, ModelFailed, TrainingBackend
from ..common.scheduler import GroupScheduler, PassKey, one_at_a_time, pass_key
from ...checkpoints.interchange import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, hf_adapter_dir
from ...utils.model_config import model_context_length, read_raw_hf_config
from ..objectives import classification_spec
from ...models.requests import Datum, ModelInput, OPTIMIZER_FAMILIES, OptimParams
from ...core.loss_registry import CLIP_KEYS, LOSS_FNS, clip_metrics, clip_thresholds

logger = logging.getLogger(__name__)

# Context window of a bare-name fake model (no directory to read it from).
FAKE_CONTEXT_LENGTH = 2048

STATE_FILE = "fake_state.json"


@dataclass
class FakeHandle(BackendHandle):
    base_model: str = ""
    lora_config: Optional[Dict[str, Any]] = None
    w: float = 0.0
    step_count: int = 0
    pending: int = 0
    metrics: Dict[str, Any] = field(default_factory=dict)
    optimizer: Optional[str] = field(kw_only=True)   # None: a base-model sampler, which never trains
    scheduler: GroupScheduler = field(init=False, repr=False)   # a base-model sampler has none


@dataclass(frozen=True)
class _PassInput:
    data: List[Datum]
    loss_fn_config: Optional[Dict[str, float]]


def _tokens_of(model_input: ModelInput) -> List[int]:
    if model_input.tokens:
        return list(model_input.tokens)
    if model_input.input_ids:
        return list(model_input.input_ids)
    return [t for chunk in model_input.chunks or [] for t in (chunk.tokens or [])]


def _datum_parts(datum: Datum):
    return datum.model_input, datum.loss_fn_inputs


def decode(tokens: List[int]) -> str:
    """The fake tokenizer: token t renders as its decimal digits, space-joined.
    Deterministic and invertible, so stop-string tests need no real tokenizer."""
    return " ".join(str(t) for t in tokens)


def logprobs_for(tokens: List[int]) -> List[float]:
    return [-(t % 7) / 7.0 for t in tokens]


FAKE_MAX_TOPK = 20   # the engine cap the service checks (handle.max_topk_logprobs)


def topk_for(tokens: List[int], k: int) -> List[List[Tuple[int, float]]]:
    """k (token_id, logprob) rows best first; the position's own token leads."""
    return [[(t if j == 0 else (t + j) % 1000, lp - j / 2.0) for j in range(k)]
            for t, lp in zip(tokens, logprobs_for(tokens))]


def _clip_range(loss_fn: str, loss_fn_config: Optional[Dict[str, float]]) -> Dict[str, float]:
    """The clip range of a loss that takes one, under the keys the GPU backends report it with."""
    return clip_metrics(clip_thresholds(loss_fn, loss_fn_config)) if CLIP_KEYS <= LOSS_FNS[loss_fn] else {}


class FakeBackend(TrainingBackend[FakeHandle]):
    needs_ray = False
    needs_gpus = False
    SUPPORTED_LOSS_FNS = frozenset(LOSS_FNS)
    SUPPORTED_SAMPLER_KINDS = frozenset({"snapshot", "inflight"})
    SUPPORTED_OPTIMIZERS = frozenset(OPTIMIZER_FAMILIES)   # both, so the protocol suite covers the family seam

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        self.overrides = overrides or {}
        self._models: Dict[str, FakeHandle] = {}
        self._trace_path = os.getenv("FAKE_BACKEND_TRACE")
        self._gate = os.getenv("FAKE_BACKEND_GATE")
        # overrides {"base_models": [...]}: the base models it serves as base-model samplers
        # (the automodel stand-in); none by default, like every GPU backend but automodel
        self._base_models = tuple(self.overrides.get("base_models", ()))
        self.serves_base_model_sampling = bool(self._base_models)
        self._bases: Dict[str, FakeHandle] = {}   # base-model samplers' handles, by handle model_id

    # --- tracing ---------------------------------------------------------
    def _trace(self, op: str, model_id: str, **kw: Any) -> None:
        if not self._trace_path:
            return
        with open(self._trace_path, "a") as f:
            f.write(json.dumps({"op": op, "model_id": model_id, **kw}, default=str) + "\n")

    def _handle(self, handle: FakeHandle, op: str) -> FakeHandle:
        if handle.failure is not None:
            raise self._failed(handle, op)
        h = self._models.get(handle.model_id)
        if h is None:
            raise BackendError(f"Model {handle.model_id} not found", backend="fake", operation=op)
        return h

    def _failed(self, handle: FakeHandle, op: str) -> ModelFailed:
        assert handle.failure is not None
        return ModelFailed(handle.failure, backend="fake", operation=op)

    def model_repositories(self, base_model: str) -> List[str]:
        return []   # a model directory's config.json is read as JSON; no model loads

    # --- lifecycle -------------------------------------------------------
    async def create_model(
        self, model_id: str, request_id: str, base_model: str, num_gpus: int,
        lora_config: Optional[Dict[str, Any]] = None, parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None, rollout_config: Optional[Dict[str, Any]] = None,
        native_root: Optional[Path] = None, *, optimizer: str,
    ) -> FakeHandle:
        if self._gate:
            while (Path(self._gate) / f"{model_id}.hold").exists():
                await asyncio.sleep(0.02)
            if (Path(self._gate) / f"{model_id}.fail").exists():
                raise BackendError(f"create of {model_id} failed by {self._gate}", backend="fake", operation="create_model")
        # A model directory is read like the GPU backends read theirs (head,
        # context window); a bare name ("fake/tiny") is the test double.
        raw = read_raw_hf_config(base_model) if (Path(base_model) / "config.json").is_file() else None
        classification = classification_spec(raw) if raw is not None else None
        context_length = model_context_length(raw) if raw is not None else FAKE_CONTEXT_LENGTH
        if classification is not None:
            raise BackendError(
                f"fake backend is language-modeling only; {base_model!r} declares a "
                f"{classification.objective.value} head",
                backend="fake", operation="create_model",
            )
        h = FakeHandle(model_id=model_id, backend_type="fake", base_model=base_model,
                       lora_config=lora_config, hf_path=base_model, context_length=context_length,
                       max_topk_logprobs=FAKE_MAX_TOPK, optimizer=optimizer)
        h.scheduler = GroupScheduler(model_id, one_at_a_time, lambda key, payloads: self._run_pass(h, key, payloads), "fake")
        self._models[model_id] = h
        self._trace("create_model", model_id, base_model=base_model, lora_config=lora_config,
                    native_root=native_root, optimizer=optimizer)
        return h

    async def delete_model(self, handle: FakeHandle) -> None:
        """The model's scheduler closes with the delete: what is queued behind it, and what is
        submitted after it, gets the scheduler's closed error. A failed model's scheduler closed
        at the failure, so its delete runs here."""
        if handle.failure is None:
            try:
                await handle.scheduler.submit_barrier(lambda: self._delete_model(handle))
                return
            except ModelFailed:   # the model failed while this delete waited
                pass
        self._models.pop(handle.model_id, None)
        self._trace("delete_model", handle.model_id)

    async def _delete_model(self, handle: FakeHandle) -> None:
        try:
            if self._gate:
                while (Path(self._gate) / f"{handle.model_id}.delete.hold").exists():
                    await asyncio.sleep(0.02)
            self._models.pop(handle.model_id, None)
            self._trace("delete_model", handle.model_id)
        finally:
            handle.scheduler.abandon("model deleted")

    async def close(self) -> None:
        for h in list(self._models.values()):
            await h.scheduler.close("server shutdown")

    async def _run_pass(self, handle: FakeHandle, key: PassKey, payloads: List[_PassInput]) -> List[Dict[str, Any]]:
        """Runs a pass the scheduler hands over. Its admission joins nothing, so a run holds one request."""
        if key.kind == "forward":
            return [self._forward(handle, p.data, key.loss_fn, p.loss_fn_config) for p in payloads]
        elif key.kind == "forward_backward":
            return [await self._forward_backward(handle, p.data, key.loss_fn, p.loss_fn_config) for p in payloads]
        else:
            raise BackendError(f"no pass of kind {key.kind!r}", backend="fake", operation="schedule")

    # --- training --------------------------------------------------------
    def _outputs(self, data: List[Datum]):
        outputs, losses = [], []
        for datum in data:
            model_input, _ = _datum_parts(datum)
            lp = logprobs_for(_tokens_of(model_input))
            losses.append(-sum(lp))
            outputs.append({"logprobs": {"data": lp, "shape": [len(lp)], "dtype": "float32"}})
        return outputs, sum(losses, 0.0)

    async def forward(self, handle: FakeHandle, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        return await handle.scheduler.submit_pass(
            pass_key(handle.model_id, "forward", loss_fn, loss_fn_config), _PassInput(data, loss_fn_config))

    def _forward(self, handle: FakeHandle, data: List[Datum], loss_fn: str,
                 loss_fn_config: Optional[Dict[str, float]]) -> Dict[str, Any]:
        h = self._handle(handle, "forward")
        if self._gate and (Path(self._gate) / f"{h.model_id}.forward.fail").exists():
            raise BackendError(f"forward of {h.model_id} failed by {self._gate}", backend="fake", operation="forward")
        outputs, _ = self._outputs(data)
        self._trace("forward", h.model_id, n=len(data), loss_fn=loss_fn, loss_fn_config=loss_fn_config)
        return {"type": "forward", "loss_fn_output_type": loss_fn, "loss_fn_outputs": outputs,
                "metrics": _clip_range(loss_fn, loss_fn_config)}

    async def forward_backward(self, handle: FakeHandle, data: List[Datum], loss_fn: str,
                               loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        return await handle.scheduler.submit_pass(
            pass_key(handle.model_id, "forward_backward", loss_fn, loss_fn_config), _PassInput(data, loss_fn_config))

    async def _forward_backward(self, handle: FakeHandle, data: List[Datum], loss_fn: str,
                                loss_fn_config: Optional[Dict[str, float]]) -> Dict[str, Any]:
        h = self._handle(handle, "forward_backward")
        if self._gate:
            while (Path(self._gate) / f"{h.model_id}.fb.hold").exists():
                await asyncio.sleep(0.02)
        outputs, loss = self._outputs(data)
        if data:
            h.pending += 1
        self._trace("forward_backward", h.model_id, n=len(data), loss_fn=loss_fn, loss_fn_config=loss_fn_config)
        metrics = {"loss:sum": loss, **_clip_range(loss_fn, loss_fn_config)}
        return {
            "loss_fn_output_type": loss_fn,
            "loss": loss,
            "metrics": metrics,
            "loss_fn_outputs": outputs,
            "deferred": False,
        }

    async def apply_optimizer_step(
        self, handle: FakeHandle, optim_params: OptimParams,
    ) -> Dict[str, Any]:
        return await handle.scheduler.submit_barrier(lambda: self._apply_optimizer_step(handle, optim_params))

    async def _apply_optimizer_step(self, handle: FakeHandle, optim_params: OptimParams) -> Dict[str, Any]:
        h = self._handle(handle, "apply_optimizer_step")
        if self._gate and (Path(self._gate) / f"{h.model_id}.step.fail_model").exists():
            h.failure = f"step failed by {self._gate}"
            h.scheduler.fail(lambda: self._failed(h, "schedule"))
            raise self._failed(h, "apply_optimizer_step")
        lr = optim_params.learning_rate
        h.step_count += 1
        h.w += lr * h.pending
        h.pending = 0
        h.weight_version += 1
        self._trace("apply_optimizer_step", h.model_id, learning_rate=lr, optim_params=optim_params.model_dump())
        return {
            "success": True,
            "grad_norm": float(h.step_count),
            "learning_rates": [],
            "model_id": h.model_id,
            "metrics": {"total_loss": 0.0, "fake_w": h.w},
            "weight_version": h.weight_version,
        }

    async def get_logprobs(self, handle: FakeHandle, data: List[Datum]) -> List[Any]:
        self._handle(handle, "get_logprobs")
        return [logprobs_for(_tokens_of(_datum_parts(d)[0])) for d in data]

    # --- generation ------------------------------------------------------
    async def update_inference_weights(self, handle: FakeHandle) -> None:
        await handle.scheduler.submit_barrier(lambda: self._update_inference_weights(handle))

    async def _update_inference_weights(self, handle: FakeHandle) -> None:
        self._trace("update_inference_weights", handle.model_id)

    async def prepare_for_generation(self, handle: FakeHandle) -> None:
        self._handle(handle, "prepare_for_generation")

    async def check_base_model(self, base_model: str) -> None:
        if base_model not in self._base_models:
            raise ValueError(f"base model {base_model!r} is not served for base-model sampling; "
                             f"served: {list(self._base_models)}")

    async def base_model_handle(self, base_model: str) -> FakeHandle:
        key = f"base:{base_model}"
        if key not in self._bases:
            self._bases[key] = FakeHandle(model_id=key, backend_type="fake", base_model=base_model, hf_path=base_model,
                                          context_length=FAKE_CONTEXT_LENGTH, max_topk_logprobs=FAKE_MAX_TOPK,
                                          optimizer=None)
        return self._bases[key]

    async def sample(
        self, handle: FakeHandle, request_id: str, prompt_tokens: List[int], num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None, prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None, topk_sample_logprobs: int = 0, topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        h = self._bases[handle.model_id] if handle.model_id in self._bases else self._handle(handle, "sample")
        if self._gate:
            while (Path(self._gate) / f"{h.model_id}.sample.hold").exists():
                await asyncio.sleep(0.02)
            if h.model_id not in self._bases:
                self._handle(handle, "sample")   # the model may have failed, or gone, while the sample was held
        params = dict(sampling_params or {})
        max_tokens = int(params.get("max_tokens") or 4)
        seed = params.get("seed")
        stop_ids = set(params.get("stop_token_ids") or [])
        stop_strs = [str(x) for x in (params.get("stop") or [])]
        self._trace("sample", h.model_id, prompt_len=len(prompt_tokens), num_samples=num_samples,
                    sampling_params=params, prompt_logprobs=prompt_logprobs, pinned_version=pinned_version,
                    topk_sample_logprobs=topk_sample_logprobs, topk_prompt_logprobs=topk_prompt_logprobs)
        sequences = []
        for i in range(num_samples):
            rng = random.Random((seed if seed is not None else sum(prompt_tokens)) * 1000 + i)
            toks, stop_reason = [], "length"
            for _ in range(max_tokens):
                t = rng.randrange(4, 1000)
                # Contract (API-CONTRACT S4/S5): the token that triggered the stop
                # is part of the returned sequence, for token ids and strings alike.
                toks.append(t)
                if t in stop_ids or (stop_strs and any(ss in decode(toks) for ss in stop_strs)):
                    stop_reason = "stop"
                    break
            seq: Dict[str, Any] = {"tokens": toks, "logprobs": logprobs_for(toks),
                                   "text": decode(toks), "stop_reason": stop_reason}
            if topk_sample_logprobs:
                seq["topk_sample_logprobs"] = topk_for(toks, topk_sample_logprobs)
            sequences.append(seq)
        out: Dict[str, Any] = {
            "sequences": sequences,
            "prompt_logprobs": ([None] + logprobs_for(prompt_tokens)[1:]) if prompt_logprobs else None,
            "weight_version": h.weight_version,
            "latest_weight_version": h.weight_version,
        }
        if topk_prompt_logprobs:
            out["topk_prompt_logprobs"] = [None] + topk_for(prompt_tokens, topk_prompt_logprobs)[1:]
        return out

    # --- checkpoints -----------------------------------------------------
    async def save_checkpoint(self, handle: FakeHandle, root: Path, step: Optional[int] = None,
                              persist: bool = True) -> None:
        if not persist:   # a sampler save writes nothing, so it waits for no training operation, as on nemo_rl
            await self._save_checkpoint(handle, root, step, persist)
            return
        await handle.scheduler.submit_barrier(lambda: self._save_checkpoint(handle, root, step, persist))

    async def _save_checkpoint(self, handle: FakeHandle, root: Path, step: Optional[int], persist: bool) -> None:
        h = self._handle(handle, "save_checkpoint")
        if persist:
            # a name starting with "slow-" writes slowly, so the protocol suite
            # can observe the store's pending state (overrides: save_delay_s)
            if root.name.startswith("slow-"):
                await asyncio.sleep(float(self.overrides.get("save_delay_s", 1.0)))
            if root.name.startswith("fail-"):
                raise BackendError("save failed by its name", backend="fake", operation="save_checkpoint")
            with open(os.path.join(root, STATE_FILE), "w") as f:
                json.dump({"w": h.w, "weight_version": h.weight_version, "base_model": h.base_model,
                           "lora_config": h.lora_config, "step": step,
                           "optimizer": {"step_count": h.step_count}}, f)
            lora_config = h.lora_config or {}
            rank = int(lora_config.get("rank", 0))
            if rank > 0:
                # The interchange adapter every backend publishes for a LoRA save
                # (deterministic bytes: w and the version), so the base class's
                # export_external_weights has something to move.
                adapter = hf_adapter_dir(str(root))
                os.makedirs(adapter)
                with open(os.path.join(adapter, ADAPTER_CONFIG_FILE), "w") as f:
                    json.dump({"peft_type": "LORA", "r": rank, "lora_alpha": lora_config.get("alpha") or rank,
                               "target_modules": ["fake_proj"]}, f, sort_keys=True)
                with open(os.path.join(adapter, ADAPTER_WEIGHTS_FILE), "wb") as f:
                    f.write(f"fake-adapter w={h.w} v={h.weight_version}\n".encode())
        self._trace("save_checkpoint", h.model_id, root=str(root), step=step, persist=persist)

    def _load_into(self, h: FakeHandle, root: Path, optimizer: bool = False) -> None:
        path = os.path.join(root, STATE_FILE)
        if not os.path.exists(path):
            raise BackendError(f"Checkpoint {root} holds no {STATE_FILE}",
                               backend="fake", operation="load_checkpoint")
        with open(path) as f:
            st = json.load(f)
        if optimizer and "optimizer" not in st:
            raise BackendError(f"Checkpoint {root} carries no optimizer state",
                               backend="fake", operation="load_checkpoint")
        h.w = st["w"]
        h.weight_version = st["weight_version"]
        if optimizer:
            h.step_count = st["optimizer"]["step_count"]

    async def load_checkpoint(self, handle: FakeHandle, root: Path,
                              optimizer: bool = False) -> None:
        await handle.scheduler.submit_barrier(lambda: self._load_checkpoint(handle, root, optimizer))

    async def _load_checkpoint(self, handle: FakeHandle, root: Path, optimizer: bool) -> None:
        h = self._handle(handle, "load_checkpoint")
        if self._gate and (Path(self._gate) / f"{h.model_id}.load.fail").exists():
            raise BackendError(f"load into {h.model_id} failed by {self._gate}", backend="fake", operation="load_checkpoint")
        self._load_into(h, root, optimizer=optimizer)
        self._trace("load_checkpoint", h.model_id, root=str(root), optimizer=optimizer)
