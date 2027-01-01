"""MLX training on one Mac. LoRA only, in this process, no Ray.

Gradients add across forward_backward calls until one AdamW step. The step's
learning rate, betas, eps, weight decay and clip come from the request.
MLX's Adam leaves bias correction off and uses eps 1e-8. The wire's AdamW
uses bias correction and its own eps, so the optimizer is built that way.

The server's MLX calls (load, adapt, pass, step, sample, checkpoint) run on one worker thread, so the engine's
event loop is not held for a pass; mlx-lm's own server keeps every MLX call on one generation thread in the same
way. In MLX a lazy array is evaluated on the stream it was built on, and each thread has its own default stream
(mlx's "Make CommandEncoder thread local", #3348; its test "test access stream in other thread" asserts the
error "There is no Stream(gpu, 0) in current thread"), so nothing lazy leaves that thread: a function run there
returns evaluated arrays or Python values.
"""
import asyncio
import json
import math
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ...checkpoints.interchange import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, hf_adapter_dir
from ...core.loss_registry import clip_metrics, clip_thresholds
from ...models.requests import AdamParams, Datum, OPTIMIZER_FAMILIES, OptimParams
from ...utils.model_config import model_context_length, read_raw_hf_config
from ..automodel.lora import tenant_seed
from ..base import BackendError, BackendHandle, SampleRequestError, TrainingBackend
from ..common.errors import NonFiniteGradNorm
from ..common.sampling.eos import ignores_eos
from ..common.importance_ratio import CLAMPED_POSITIONS, RATIO_LOG_CLAMP
from ..objectives import classification_spec
from .lora import LoraSpec, adapt, lora_spec, seed_factors, tied_embedding_owner

_LOSS = frozenset({"cross_entropy", "importance_sampling", "ppo"})
_CE_KEYS = ("target_tokens", "weights")
_RL_KEYS = ("target_tokens", "logprobs", "advantages")


@dataclass
class MlxHandle(BackendHandle):
    spec: Optional[LoraSpec] = None
    model: Any = None
    tokenizer: Any = None   # mlx-lm's wrapper: the EOS ids and the decode that stop strings need
    opt: Any = None
    accum: Any = None
    passes: int = 0
    # the rows of the model's logits, read when the model is adapted; no default, as 0 would refuse every id
    vocabulary: int = field(kw_only=True)
    # one event per job of this model that the thread holds or runs; set when its caller is gone
    jobs: Set[threading.Event] = field(default_factory=set)


class _Abandoned(Exception):
    """Raised on the MLX thread by a job whose caller was cancelled or whose model was deleted."""


def _tokens(datum: Datum, op: str) -> List[int]:
    model_input = datum.model_input
    if model_input.chunks and any(chunk.type == "image" for chunk in model_input.chunks):
        raise BackendError("mlx does not train image inputs", backend="mlx", operation=op)
    if model_input.tokens:
        return list(model_input.tokens)
    if model_input.input_ids:
        return list(model_input.input_ids)
    return [token for chunk in model_input.chunks or [] for token in (chunk.tokens or [])]


def _column(datum: Datum, key: str, op: str) -> List[float]:
    tensor = datum.loss_fn_inputs.get(key)
    if tensor is None:
        raise BackendError(f"loss input {key} is missing", backend="mlx", operation=op)
    values = tensor.values
    # A proto body arrives as a numpy array. mx.array rejects its int64 scalars.
    if hasattr(values, "tolist"):
        values = values.tolist()
    return list(values)


def _id_error(what: str, values: Sequence[Any], vocabulary: int) -> Optional[str]:
    """Why `values` are not token ids of a model whose logits have `vocabulary` rows, or None. MLX does not
    check an index: an id past the rows reads zeros and a negative one counts from the end, and the pass
    returns a value (the 4-bit Qwen2.5-0.5B scored target 10**7 at -9.98). A loss input's values are
    List[Any] on the wire, so a value that is not a number is refused first, a bool among them, as
    SamplingParams.stop_token_ids refuses one (int(True) is token 1). Then the bound is checked on the value as
    sent, as int() reads -0.5 as token 0; then a value that is not an integer is refused, as int() reads 15.9
    as token 15."""
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{what} holds token id {value!r}, which is not an integer"
        if not 0 <= value < vocabulary:
            return f"{what} holds token id {value}, outside the model's vocabulary of {vocabulary}"
        if not float(value).is_integer():
            return f"{what} holds token id {value}, which is not an integer"
    return None


def _token_ids(datum: Datum, vocabulary: int, op: str) -> Tuple[List[int], List[int]]:
    """The datum's input and target ids, as every route reads them: refused with a BackendError naming `op`
    and the field when one is not an id of the model."""
    ids = []
    for what, values in (("model_input", _tokens(datum, op)), ("target_tokens", _column(datum, "target_tokens", op))):
        error = _id_error(what, values, vocabulary)
        if error is not None:
            raise BackendError(error, backend="mlx", operation=op)
        ids.append([int(value) for value in values])
    return ids[0], ids[1]


def _memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "insufficient memory" in text


class MlxBackend(TrainingBackend[MlxHandle]):
    needs_ray = False
    needs_gpus = False
    SUPPORTED_LOSS_FNS = _LOSS
    SUPPORTED_OPTIMIZERS = frozenset({"adamw"})

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        super().__init__(overrides)
        self._models: Dict[str, MlxHandle] = {}
        self._mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

    async def _run(self, fn, *args):
        """`fn(*args)` on the MLX thread."""
        return await asyncio.get_running_loop().run_in_executor(self._mlx, fn, *args)

    async def _job(self, held: MlxHandle, op: str, fn, *args):
        """`fn(*args, abandoned)` on the MLX thread, for one model. The thread cannot be interrupted, so
        `abandoned` is set when the caller is cancelled or the model is deleted. A job that finds it set
        before it starts does not run; `fn` reads it again before it changes the model or goes on (a pass
        before it keeps its gradients, a sample before each token)."""
        abandoned = threading.Event()

        def run():
            if abandoned.is_set():
                raise _Abandoned()
            return fn(*args, abandoned)

        held.jobs.add(abandoned)
        try:
            return await self._run(run)
        except asyncio.CancelledError:
            abandoned.set()
            raise
        except _Abandoned as exc:
            raise BackendError(f"Model {held.model_id} was deleted during {op}", backend="mlx", operation=op) from exc
        finally:
            held.jobs.discard(abandoned)

    def _handle(self, handle: MlxHandle, op: str) -> MlxHandle:
        found = self._models.get(handle.model_id)
        if found is None:
            raise BackendError(f"Model {handle.model_id} not found", backend="mlx", operation=op)
        return found

    async def close(self) -> None:
        # a job that runs is not interrupted; the queued ones are dropped
        self._mlx.shutdown(wait=False, cancel_futures=True)

    def open_model(self, model_id: str, model, tokenizer, spec: LoraSpec, base_model: str,
                   context_length: int) -> MlxHandle:
        """Adapt `model` and keep it. create_model loads the base model first."""
        handle = _adapted(model_id, model, tokenizer, spec, base_model, context_length)
        self._models[model_id] = handle
        return handle

    async def create_model(
        self, model_id: str, request_id: str, base_model: str, num_gpus: int,
        lora_config: Optional[Dict[str, Any]] = None, parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None, rollout_config: Optional[Dict[str, Any]] = None,
        native_root: Optional[Path] = None, *, optimizer: str,
    ) -> MlxHandle:
        if optimizer not in self.SUPPORTED_OPTIMIZERS:
            raise BackendError(
                f"optimizer {optimizer!r} is not served; served: {', '.join(sorted(self.SUPPORTED_OPTIMIZERS))}",
                backend="mlx", operation="create_model",
            )
        if parallelism and any(value not in (None, 1, "1") for value in parallelism.values()):
            raise BackendError("mlx trains on one Mac", backend="mlx", operation="create_model")
        spec = lora_spec(lora_config)
        try:
            raw = await asyncio.to_thread(read_raw_hf_config, base_model)
            classification = classification_spec(raw)
        except Exception as exc:
            raise BackendError(
                f"could not read the config of {base_model}: {exc}", backend="mlx", operation="create_model",
                original_error=exc,
            ) from exc
        if classification is not None:
            raise BackendError(
                f"the mlx backend is language-modeling only; {base_model!r} declares a "
                f"{classification.objective.value} head",
                backend="mlx", operation="create_model")
        try:
            context_length = model_context_length(raw)
        except ValueError as exc:
            raise BackendError(str(exc), backend="mlx", operation="create_model") from exc
        try:
            from mlx_lm import load
            model, tokenizer = await self._run(load, base_model)
        except Exception as exc:
            if _memory(exc):
                raise BackendError(
                    f"out of memory loading {base_model}", backend="mlx", operation="create_model", original_error=exc,
                ) from exc
            raise BackendError(
                f"could not load {base_model}", backend="mlx", operation="create_model", original_error=exc,
            ) from exc
        # The model is kept only here, on the loop: a create cancelled while the thread still adapts
        # leaves nothing registered, and the thread's result is dropped with its model.
        try:
            handle = await self._run(_adapted, model_id, model, tokenizer, spec, base_model, context_length)
        except BackendError:
            raise
        except Exception as exc:
            reason = "out of memory adapting" if _memory(exc) else "could not adapt"
            raise BackendError(
                f"{reason} {base_model}: {exc}", backend="mlx", operation="create_model", original_error=exc,
            ) from exc
        self._models[model_id] = handle
        return handle

    async def delete_model(self, handle: MlxHandle) -> None:
        self._models.pop(handle.model_id, None)
        for abandoned in handle.jobs:   # a long sample of this model stops at its next token
            abandoned.set()

        def release():
            handle.model = None
            handle.accum = None

        await self._run(release)   # behind the model's jobs that the thread already holds

    async def forward(self, handle: MlxHandle, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        held = self._handle(handle, "forward")
        # before the job: a refused request does not wait behind the queued ones
        ids = [_token_ids(datum, held.vocabulary, "forward") for datum in data]
        loss, outputs, metrics = await self._job(
            held, "forward", _pass, held, data, ids, loss_fn, loss_fn_config, False)
        return {"type": "forward", "loss_fn_output_type": loss_fn, "loss_fn_outputs": outputs, "metrics": metrics,
                "loss": loss}

    async def forward_backward(self, handle: MlxHandle, data: List[Datum], loss_fn: str,
                               loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        held = self._handle(handle, "forward_backward")
        ids = [_token_ids(datum, held.vocabulary, "forward_backward") for datum in data]
        loss, outputs, metrics = await self._job(
            held, "forward_backward", _pass, held, data, ids, loss_fn, loss_fn_config, True)
        return {"loss_fn_output_type": loss_fn, "loss": loss, "metrics": {"loss:sum": loss, **metrics},
                "loss_fn_outputs": outputs, "deferred": False}

    async def apply_optimizer_step(self, handle: MlxHandle, optim_params: OptimParams) -> Dict[str, Any]:
        held = self._handle(handle, "apply_optimizer_step")
        if held.accum is None or held.passes == 0:
            raise BackendError("no gradients to step", backend="mlx", operation="apply_optimizer_step")
        if not isinstance(optim_params, AdamParams):
            raise BackendError("mlx steps AdamW only", backend="mlx", operation="apply_optimizer_step")
        try:
            return await self._job(held, "apply_optimizer_step", lambda _abandoned: _step(held, optim_params))
        except NonFiniteGradNorm as exc:
            raise BackendError(str(exc), backend="mlx", operation="apply_optimizer_step") from exc

    async def get_logprobs(self, handle: MlxHandle, data: List[Datum]) -> List[Any]:
        held = self._handle(handle, "get_logprobs")
        rows = []
        for datum in data:
            # Entry i scores target i under the input up to and including token i, as the loss does.
            # Without targets there is no such row: the input's own tokens would be scored one position late.
            tokens, chosen = _token_ids(datum, held.vocabulary, "get_logprobs")
            if len(chosen) != len(tokens):
                raise BackendError(
                    f"target_tokens has length {len(chosen)} and the input has length {len(tokens)}",
                    backend="mlx", operation="get_logprobs",
                )
            rows.append((tokens, chosen))
        # one job for the batch: a delete between two datums would leave the later ones no model
        return await self._job(
            held, "get_logprobs",
            lambda _abandoned: [_token_logprobs(held.model, tokens, chosen) for tokens, chosen in rows])

    async def update_inference_weights(self, handle: MlxHandle) -> None:
        self._handle(handle, "update_inference_weights")

    async def prepare_for_generation(self, handle: MlxHandle) -> None:
        self._handle(handle, "prepare_for_generation")

    async def sample(
        self, handle: MlxHandle, request_id: str, prompt_tokens: List[int], num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None, prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None, topk_sample_logprobs: int = 0, topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        held = self._handle(handle, "sample")
        error = _id_error("the prompt", prompt_tokens, held.vocabulary)
        if error is not None:
            raise SampleRequestError(error, backend="mlx")
        if topk_sample_logprobs or topk_prompt_logprobs:
            raise SampleRequestError("mlx does not serve top-k logprobs", backend="mlx")
        params = dict(sampling_params or {})
        if params.get("max_tokens") is None:
            raise SampleRequestError("max_tokens is required", backend="mlx")
        max_tokens = int(params["max_tokens"])
        if held.context_length is not None and len(prompt_tokens) + max_tokens > held.context_length:
            raise SampleRequestError(
                f"prompt ({len(prompt_tokens)}) + max_tokens ({max_tokens}) exceeds context {held.context_length}",
                backend="mlx",
            )
        stop_strings = list(params.get("stop") or [])
        if "" in stop_strings:
            raise SampleRequestError("an empty stop string matches every text", backend="mlx")
        stop_ids = set(params.get("stop_token_ids") or [])
        if not ignores_eos(params):
            stop_ids |= set(held.tokenizer.eos_token_ids)
        return await self._job(held, "sample", _sample, held, prompt_tokens, num_samples, params, max_tokens,
                               stop_ids, stop_strings, prompt_logprobs)

    async def save_checkpoint(self, handle: MlxHandle, root: Path, step: Optional[int] = None,
                              persist: bool = True) -> None:
        if not persist:
            return
        held = self._handle(handle, "save_checkpoint")
        await self._job(held, "save_checkpoint", lambda _abandoned: _save(held, root))

    async def load_checkpoint(self, handle: MlxHandle, root: Path, optimizer: bool = False) -> None:
        held = self._handle(handle, "load_checkpoint")
        await self._job(held, "load_checkpoint", lambda _abandoned: _load(held, root, optimizer))


def _pass(handle: MlxHandle, data: List[Datum], ids: List[Tuple[List[int], List[int]]], loss_fn: str,
          loss_fn_config: Optional[Dict[str, float]], accumulate: bool, abandoned: threading.Event):
    """One forward (accumulate False) or forward_backward pass over `data`, whose input and target ids are
    `ids`, as _token_ids read them."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map

    op = "forward_backward" if accumulate else "forward"
    if loss_fn not in _LOSS:
        raise BackendError(f"loss {loss_fn!r} is not served", backend="mlx", operation=op)
    # LoRA dropout is on only where gradients are taken: the LoRA modules `adapt` builds start in
    # training mode, whatever mode mlx-lm left the base model in.
    handle.model.train(accumulate)
    try:
        if not accumulate:
            loss, rows, clamped = _batch_loss(handle.model, data, ids, loss_fn, loss_fn_config, op)
            mx.eval(loss, rows, clamped)
            return float(loss), _wire(rows), _metrics(loss_fn, loss_fn_config, clamped)
        captured: Dict[str, Any] = {}

        def loss_of(model):
            loss, rows, clamped = _batch_loss(model, data, ids, loss_fn, loss_fn_config, op)
            captured["rows"], captured["clamped"] = rows, clamped
            return loss

        loss, grads = nn.value_and_grad(handle.model, loss_of)(handle.model)
        mx.eval(loss, captured["rows"], captured["clamped"], grads)
    except BackendError:
        raise
    except Exception as exc:
        if _memory(exc):
            raise BackendError("out of memory", backend="mlx", operation=op, original_error=exc) from exc
        raise
    loss = float(loss)
    if abandoned.is_set():
        raise _Abandoned()   # nobody takes this pass's result: its gradients must not reach a step
    # A pass whose loss is not finite is refused where its result enters the server. Its gradients
    # are not kept, so the step that follows it works on the finite passes only.
    if math.isfinite(loss):
        if handle.accum is None:
            handle.accum = grads
        else:
            handle.accum = tree_map(lambda left, right: left + right, handle.accum, grads)
        handle.passes += 1
    return loss, _wire(captured["rows"]), _metrics(loss_fn, loss_fn_config, captured["clamped"])


def _adapted(model_id: str, model, tokenizer, spec: LoraSpec, base_model: str, context_length: int) -> MlxHandle:
    import mlx.core as mx
    import mlx.optimizers as optim

    adapt(model, spec)
    # one seed starts one LoRA, as on automodel: its tenant_seed, and each factor keyed by its PEFT name
    seed_factors(model, tenant_seed(model_id, spec.seed), lambda path, module: _adapter_keys(path, module)[0])
    mx.eval(model.parameters())   # the new LoRA factors are lazy until here; see the module docstring
    vocabulary = int(model(mx.array([[0]])).shape[-1])
    opt = optim.AdamW(
        learning_rate=1e-4, betas=[0.9, 0.95], eps=1e-12, weight_decay=0.0, bias_correction=True,
    )
    return MlxHandle(
        model_id=model_id, backend_type="mlx", spec=spec, model=model, tokenizer=tokenizer, opt=opt,
        hf_path=base_model, context_length=context_length, max_topk_logprobs=0, vocabulary=vocabulary,
    )


def _step(held: MlxHandle, optim_params: AdamParams) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map

    grads = held.accum
    norm = _grad_norm(grads)
    if not math.isfinite(norm):
        # no update: a NaN norm would scale the clip by 1 and write NaN into the adapter for good
        held.accum = None
        held.passes = 0
        raise NonFiniteGradNorm(norm)
    clip = float(optim_params.grad_clip_norm)
    if clip > 0:
        scale = min(1.0, clip / (norm + 1e-12))
        grads = tree_map(lambda g: g * scale, grads)
    held.opt.learning_rate = float(optim_params.learning_rate)
    held.opt.betas = [float(optim_params.beta1), float(optim_params.beta2)]
    held.opt.eps = float(optim_params.eps)
    held.opt.weight_decay = float(optim_params.weight_decay)
    held.opt.update(held.model, grads)
    mx.eval(tree_flatten(held.model.trainable_parameters()))
    held.accum = None
    held.passes = 0
    held.weight_version += 1
    # the norm before the clip, as every backend reports it
    return {"success": True, "grad_norm": norm, "metrics": {"grad_norm": norm}, "weight_version": held.weight_version}


def _metrics(loss_fn: str, loss_fn_config: Optional[Dict[str, float]], clamped) -> Dict[str, float]:
    if loss_fn == "cross_entropy":
        return {}
    metrics: Dict[str, float] = {f"{CLAMPED_POSITIONS}:sum": int(clamped.item())}
    if loss_fn == "ppo":
        metrics.update(clip_metrics(clip_thresholds(loss_fn, loss_fn_config)))
    return metrics


def _grad_norm(grads) -> float:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    squares = [mx.sum(value * value) for _key, value in tree_flatten(grads)]
    norm = mx.sqrt(sum(squares))
    mx.eval(norm)
    return float(norm)


def _batch_loss(model, data: List[Datum], ids: List[Tuple[List[int], List[int]]], loss_fn: str,
                loss_fn_config: Optional[Dict[str, float]], op: str):
    import mlx.core as mx

    total = mx.array(0.0)
    clamped = mx.array(0)
    outputs = []
    keys = [key for key in (_CE_KEYS if loss_fn == "cross_entropy" else _RL_KEYS) if key != "target_tokens"]
    for datum, (tokens, target_ids) in zip(data, ids):
        columns = {"target_tokens": target_ids, **{key: _column(datum, key, op) for key in keys}}
        if loss_fn != "cross_entropy" and "mask" in datum.loss_fn_inputs:   # optional: the cookbook sends none
            columns["mask"] = _column(datum, "mask", op)
        width = len(tokens)
        for key, values in columns.items():
            if len(values) != width:
                raise BackendError(
                    f"{key} has length {len(values)} and the input has length {width}",
                    backend="mlx", operation=op,
                )
        logits = model(mx.array(tokens)[None])
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(target_ids, dtype=mx.int32)
        chosen = logprobs[0, mx.arange(width), targets]
        if loss_fn == "cross_entropy":
            weights = mx.array(columns["weights"])
            # a weight of 0 selects the position out: 0 * a logprob of -inf would be NaN
            loss = mx.sum(mx.where(weights != 0, -chosen * weights, 0.0))
        else:
            advantage = mx.array(columns["advantages"])
            if "mask" in columns:
                advantage = mx.where(mx.array(columns["mask"]) != 0, advantage, 0.0)
            # The guard of common/importance_ratio.importance_ratio, in MLX: where A = 0 the term is 0 by
            # the formula, so the position is selected out before exp (an extreme q there cannot give
            # inf * 0); elsewhere the log-ratio is clamped, and the clamped positions are counted.
            log_ratio = mx.where(advantage != 0, chosen - mx.array(columns["logprobs"]), 0.0)
            ratio = mx.exp(mx.clip(log_ratio, -RATIO_LOG_CLAMP, RATIO_LOG_CLAMP))
            clamped = clamped + mx.sum(mx.abs(log_ratio) > RATIO_LOG_CLAMP)
            if loss_fn == "importance_sampling":
                loss = -mx.sum(ratio * advantage)
            else:
                low, high = clip_thresholds(loss_fn, loss_fn_config)
                clipped = mx.clip(ratio, low, high) * advantage
                loss = -mx.sum(mx.minimum(ratio * advantage, clipped))
        total = total + loss
        outputs.append(chosen)
    return total, outputs, clamped


def _wire(rows) -> List[Dict[str, Any]]:
    return [{"logprobs": {"data": [float(v) for v in row.tolist()], "shape": [int(row.shape[0])], "dtype": "float32"}}
            for row in rows]


def _token_logprobs(model, tokens: List[int], targets: List[int]) -> List[float]:
    """log p(targets[i] | tokens[:i + 1]) for each i, dropout off."""
    import mlx.core as mx

    model.eval()
    logits = model(mx.array(tokens)[None])
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    chosen = logprobs[0, mx.arange(len(tokens)), mx.array(targets, dtype=mx.int32)]
    mx.eval(chosen)
    return [float(v) for v in chosen.tolist()]


def _sample(held: MlxHandle, prompt: List[int], num_samples: int, params: Dict[str, Any], max_tokens: int,
            stop_ids: set, stop_strings: List[str], prompt_logprobs: bool,
            abandoned: threading.Event) -> Dict[str, Any]:
    import mlx.core as mx

    held.model.eval()
    if params.get("seed") is not None:
        mx.random.seed(int(params["seed"]))
    sequences = []
    for _ in range(num_samples):
        tokens, logprobs, reason = _generate(held, prompt, max_tokens, params, stop_ids, stop_strings, abandoned)
        sequences.append({"tokens": tokens, "logprobs": logprobs, "stop_reason": reason})
    prompt_lp = None
    if prompt_logprobs and prompt:
        # entry i is log p(prompt[i] | prompt[:i]); the first token has no context
        prompt_lp = [None] + _token_logprobs(held.model, prompt[:-1], prompt[1:]) if len(prompt) > 1 else [None]
    return {"sequences": sequences, "prompt_logprobs": prompt_lp, "weight_version": held.weight_version,
            "latest_weight_version": held.weight_version}


def _draw(token_logprobs, params: Dict[str, Any]) -> int:
    """A token id from the temperature-1 log-probabilities, in vLLM's order (its apply_top_k_top_p):
    temperature scales, top-k keeps the k most likely, top-p takes its nucleus of what top-k kept.
    Top-p 1, and a top-k that is not inside the vocabulary (the wire's -1 and 0, or one at least as
    large), filter nothing."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm.sample_utils import apply_top_k, apply_top_p

    raw_temperature = params.get("temperature")
    temperature = 1.0 if raw_temperature is None else float(raw_temperature)
    # Below float32's smallest normal number the draw is greedy, as at 0: Metal flushes a subnormal float32 to 0, so
    # a temperature of 1e-38 divides by 0, and the most likely token's 0 / 0 is NaN.
    if temperature < np.finfo(np.float32).tiny:
        return int(mx.argmax(token_logprobs).item())
    # The division is in float32: in float16 a temperature below about 3e-8 rounds to 0, and a log-probability
    # divided by a small temperature passes float16's -65504 and becomes -inf. The most likely token is shifted to 0
    # before it: near float32's smallest normal every unshifted value passes float32's range too, and logsumexp of
    # values that are all -inf is NaN.
    token_logprobs = token_logprobs.astype(mx.float32)
    scaled = (token_logprobs - mx.max(token_logprobs)) / temperature
    scaled = (scaled - mx.logsumexp(scaled))[None]
    top_p, top_k = params.get("top_p"), params.get("top_k")
    if top_k is not None and 0 < int(top_k) < token_logprobs.shape[-1]:
        scaled = apply_top_k(scaled, int(top_k))
        scaled = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)   # apply_top_p reads probabilities
    if top_p is not None and float(top_p) < 1.0:
        scaled = apply_top_p(scaled, float(top_p))
    return int(mx.random.categorical(scaled).item())


def _generate(held: MlxHandle, prompt: List[int], max_tokens: int, params: Dict[str, Any], stop_ids: set,
              stop_strings: List[str], abandoned: threading.Event):
    """One sequence. A logprob is the token's under the model at temperature 1, before top-p and top-k.
    The sequence ends with the stop id, or with the token that completes a stop string."""
    import mlx.core as mx

    tokens = list(prompt)
    logprobs = []
    reason = "length"
    for _ in range(max_tokens):
        if abandoned.is_set():
            raise _Abandoned()
        logits = held.model(mx.array(tokens)[None])[0, -1]
        token_logprobs = logits - mx.logsumexp(logits)
        nxt = _draw(token_logprobs, params)
        logprobs.append(float(token_logprobs[nxt].item()))
        tokens.append(nxt)
        if nxt in stop_ids or (
                stop_strings and any(s in held.tokenizer.decode(tokens[len(prompt):]) for s in stop_strings)):
            reason = "stop"
            break
    return tokens[len(prompt):], logprobs, reason


def _save(held: MlxHandle, root: Path) -> None:
    _write_adapter(held, root)
    with open(root / "mlx_optim.pkl", "wb") as handle_file:
        pickle.dump(held.opt.state, handle_file)


def _load(held: MlxHandle, root: Path, optimizer: bool) -> None:
    import mlx.core as mx
    import numpy as np
    from safetensors.numpy import load_file

    weights = Path(hf_adapter_dir(str(root))) / ADAPTER_WEIGHTS_FILE
    if not weights.is_file():
        raise BackendError(f"no adapter at {weights}", backend="mlx", operation="load_checkpoint")
    _read_adapter(held, load_file(str(weights)), np, mx)
    if not optimizer:
        return
    blob = root / "mlx_optim.pkl"
    if not blob.is_file():
        raise BackendError(f"no optimizer state at {blob}", backend="mlx", operation="load_checkpoint")
    with open(blob, "rb") as handle_file:
        held.opt.state = pickle.load(handle_file)


def _adapter_keys(path: str, module) -> tuple:
    """The two PEFT keys of the LoRA module at `path`. PEFT names an embedding's factors
    lora_embedding_A / lora_embedding_B, parameters with no `.weight`."""
    from mlx_lm.tuner.lora import LoRAEmbedding

    stem = f"base_model.model.{path}"
    if isinstance(module, LoRAEmbedding):
        return f"{stem}.lora_embedding_A", f"{stem}.lora_embedding_B"
    return f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"


def _write_adapter(handle: MlxHandle, root: Path) -> None:
    import numpy as np
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear
    from safetensors.numpy import save_file

    spec = handle.spec
    if spec is None:
        raise BackendError("mlx model has no LoRA spec", backend="mlx", operation="save_checkpoint")
    tensors = {}
    modules = []
    for path, module in handle.model.named_modules():
        if not isinstance(module, (LoRALinear, LoRAEmbedding)):   # adapt builds no other LoRA type
            continue
        key_a, key_b = _adapter_keys(path, module)
        # mlx stores A as (in, rank) and B as (rank, out). PEFT stores A as (rank, in) and B as (out, rank).
        # safetensors writes a non-contiguous view as the base buffer, so the transpose has to be packed.
        tensors[key_a] = np.ascontiguousarray(np.array(module.lora_a).T)
        tensors[key_b] = np.ascontiguousarray(np.array(module.lora_b).T)
        modules.append(path.rsplit(".", 1)[-1])
    adapter = Path(hf_adapter_dir(str(root)))
    adapter.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(adapter / ADAPTER_WEIGHTS_FILE))
    config = {
        "peft_type": "LORA",
        "r": spec.rank,
        "lora_alpha": spec.alpha,
        "lora_dropout": spec.dropout,
        "target_modules": sorted(set(modules)),
    }
    owner = tied_embedding_owner(handle.model)
    if owner is not None and isinstance(owner.embed_tokens, LoRAEmbedding):
        # MLX applies a tied embedding's factors on the output side too (LoRAEmbedding.as_linear). PEFT does
        # so only with this switch; without it the logits differ (tests/mlx/test_peft_parity.py).
        config["ensure_weight_tying"] = True
    (adapter / ADAPTER_CONFIG_FILE).write_text(json.dumps(config))


def _read_adapter(handle: MlxHandle, state: Dict[str, Any], np, mx) -> None:
    """Set every LoRA factor from `state`. An adapter of another rank or of other layers is refused before any
    factor is set: MLX takes a factor of any shape, so the model would run on another rank than its spec, and a key
    this model does not read would be dropped. The layers are checked in the order of their paths, so the key a
    refusal names does not depend on the order mlx lists modules in."""
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

    factors = []
    read = set()
    for path, module in sorted(handle.model.named_modules(), key=lambda item: item[0]):
        if not isinstance(module, (LoRALinear, LoRAEmbedding)):
            continue
        key_a, key_b = _adapter_keys(path, module)
        a = state.get(key_a)
        b = state.get(key_b)
        if a is None or b is None:
            raise BackendError(f"adapter is missing {key_a} or {key_b}", backend="mlx", operation="load_checkpoint")
        for key, stored, current in ((key_a, a, module.lora_a), (key_b, b, module.lora_b)):
            if tuple(stored.shape) != tuple(current.shape)[::-1]:
                raise BackendError(
                    f"{key} has shape {list(stored.shape)} in the adapter and {list(current.shape)[::-1]} in this "
                    f"model", backend="mlx", operation="load_checkpoint")
        factors.append((module, a, b))
        read.update((key_a, key_b))
    unread = sorted(set(state) - read)
    if unread:
        raise BackendError(
            f"the adapter holds {len(unread)} keys this model does not read; the first is {unread[0]}",
            backend="mlx", operation="load_checkpoint")
    for module, a, b in factors:
        module.lora_a = mx.array(np.array(a).T)
        module.lora_b = mx.array(np.array(b).T)
    mx.eval(handle.model.parameters())


# The registry of optimizer families the rest of the server names. Imported so a
# missing adamw here fails at import rather than at the first create.
assert "adamw" in OPTIMIZER_FAMILIES
