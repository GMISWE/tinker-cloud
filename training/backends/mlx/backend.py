"""MLX training on one Mac. LoRA only, in this process, no Ray.

Gradients add across forward_backward calls until one AdamW step. The step's
learning rate, betas, eps, weight decay and clip come from the request.
MLX's Adam leaves bias correction off and uses eps 1e-8. The wire's AdamW
uses bias correction and its own eps, so the optimizer is built that way.
"""
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...checkpoints.interchange import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, hf_adapter_dir
from ...core.loss_registry import clip_metrics, clip_thresholds
from ...models.requests import Datum, OPTIMIZER_FAMILIES, OptimParams
from ..base import BackendError, BackendHandle, SampleRequestError, TrainingBackend
from .lora import LoraSpec, adapt, lora_spec

_LOSS = frozenset({"cross_entropy", "importance_sampling", "ppo"})
_CE_KEYS = ("target_tokens", "weights")
_RL_KEYS = ("target_tokens", "logprobs", "advantages")


@dataclass
class MlxHandle(BackendHandle):
    spec: Optional[LoraSpec] = None
    model: Any = None
    opt: Any = None
    accum: Any = None
    passes: int = 0


def _tokens(datum: Datum) -> List[int]:
    model_input = datum.model_input
    if model_input.chunks and any(chunk.type == "image" for chunk in model_input.chunks):
        raise BackendError("mlx does not train image inputs", backend="mlx", operation="forward_backward")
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

    def _handle(self, handle: MlxHandle, op: str) -> MlxHandle:
        found = self._models.get(handle.model_id)
        if found is None:
            raise BackendError(f"Model {handle.model_id} not found", backend="mlx", operation=op)
        return found

    def open_model(self, model_id: str, model, spec: LoraSpec, base_model: str, context_length: int) -> MlxHandle:
        """Adapt `model` and keep it. create_model loads from a checkpoint first, then calls this."""
        import mlx.optimizers as optim

        adapt(model, spec)
        opt = optim.AdamW(
            learning_rate=1e-4, betas=[0.9, 0.95], eps=1e-12, weight_decay=0.0, bias_correction=True,
        )
        handle = MlxHandle(
            model_id=model_id, backend_type="mlx", spec=spec, model=model, opt=opt,
            hf_path=base_model, context_length=context_length, max_topk_logprobs=0,
        )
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
            from mlx_lm import load
            model, _tokenizer = load(base_model)
        except BackendError:
            raise
        except Exception as exc:
            if _memory(exc):
                raise BackendError(
                    f"out of memory loading {base_model}", backend="mlx", operation="create_model", original_error=exc,
                ) from exc
            raise BackendError(
                f"could not load {base_model}", backend="mlx", operation="create_model", original_error=exc,
            ) from exc
        return self.open_model(model_id, model, spec, base_model, context_length=2048)

    async def delete_model(self, handle: MlxHandle) -> None:
        self._models.pop(handle.model_id, None)
        handle.model = None
        handle.accum = None

    async def forward(self, handle: MlxHandle, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        held = self._handle(handle, "forward")
        loss, outputs, metrics = self._pass(held, data, loss_fn, loss_fn_config, accumulate=False)
        return {"type": "forward", "loss_fn_output_type": loss_fn, "loss_fn_outputs": outputs, "metrics": metrics,
                "loss": loss}

    async def forward_backward(self, handle: MlxHandle, data: List[Datum], loss_fn: str,
                               loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        held = self._handle(handle, "forward_backward")
        loss, outputs, metrics = self._pass(held, data, loss_fn, loss_fn_config, accumulate=True)
        return {"loss_fn_output_type": loss_fn, "loss": loss, "metrics": {"loss:sum": loss, **metrics},
                "loss_fn_outputs": outputs, "deferred": False}

    async def apply_optimizer_step(self, handle: MlxHandle, optim_params: OptimParams) -> Dict[str, Any]:
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_map

        held = self._handle(handle, "apply_optimizer_step")
        if held.accum is None or held.passes == 0:
            raise BackendError("no gradients to step", backend="mlx", operation="apply_optimizer_step")
        if getattr(optim_params, "type", None) != "adamw":
            raise BackendError("mlx steps AdamW only", backend="mlx", operation="apply_optimizer_step")
        grads = held.accum
        norm = _grad_norm(grads)
        clip = float(optim_params.grad_clip_norm)
        if clip > 0:
            scale = min(1.0, clip / (norm + 1e-12))
            grads = tree_map(lambda g: g * scale, grads)
            norm = min(norm, clip)
        held.opt.learning_rate = float(optim_params.learning_rate)
        held.opt.betas = [float(optim_params.beta1), float(optim_params.beta2)]
        held.opt.eps = float(optim_params.eps)
        held.opt.weight_decay = float(optim_params.weight_decay)
        held.opt.update(held.model, grads)
        mx.eval(tree_flatten(held.model.trainable_parameters()))
        held.accum = None
        held.passes = 0
        held.weight_version += 1
        return {"success": True, "grad_norm": norm, "metrics": {"grad_norm": norm}, "weight_version": held.weight_version}

    async def get_logprobs(self, handle: MlxHandle, data: List[Datum]) -> List[Any]:
        held = self._handle(handle, "get_logprobs")
        rows = []
        for datum in data:
            tokens = _tokens(datum)
            targets = datum.loss_fn_inputs.get("target_tokens")
            chosen = [int(v) for v in targets.values] if targets is not None else tokens
            if len(chosen) != len(tokens):
                raise BackendError(
                    f"target_tokens has length {len(chosen)} and the input has length {len(tokens)}",
                    backend="mlx", operation="get_logprobs",
                )
            rows.append(_token_logprobs(held.model, tokens, chosen))
        return rows

    async def update_inference_weights(self, handle: MlxHandle) -> None:
        self._handle(handle, "update_inference_weights")

    async def prepare_for_generation(self, handle: MlxHandle) -> None:
        self._handle(handle, "prepare_for_generation")

    async def sample(
        self, handle: MlxHandle, request_id: str, prompt_tokens: List[int], num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None, prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None, topk_sample_logprobs: int = 0, topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        import mlx.core as mx

        held = self._handle(handle, "sample")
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
        raw_temperature = params.get("temperature")
        temperature = 1.0 if raw_temperature is None else float(raw_temperature)
        if params.get("seed") is not None:
            mx.random.seed(int(params["seed"]))
        stop_ids = set(params.get("stop_token_ids") or [])
        sequences = []
        for _ in range(num_samples):
            tokens, logprobs, reason = _generate(held.model, prompt_tokens, max_tokens, temperature, stop_ids)
            sequences.append({"tokens": tokens, "logprobs": logprobs, "stop_reason": reason})
        prompt_lp = None
        if prompt_logprobs and prompt_tokens:
            prompt_lp = [None] + _token_logprobs(held.model, prompt_tokens, prompt_tokens)[1:]
        return {"sequences": sequences, "prompt_logprobs": prompt_lp, "weight_version": held.weight_version,
                "latest_weight_version": held.weight_version}

    async def save_checkpoint(self, handle: MlxHandle, root: Path, step: Optional[int] = None,
                              persist: bool = True) -> None:
        if not persist:
            return
        held = self._handle(handle, "save_checkpoint")
        _write_adapter(held, root)
        with open(root / "mlx_optim.pkl", "wb") as handle_file:
            pickle.dump(held.opt.state, handle_file)

    async def load_checkpoint(self, handle: MlxHandle, root: Path, optimizer: bool = False) -> None:
        import mlx.core as mx
        import numpy as np
        from safetensors.numpy import load_file

        held = self._handle(handle, "load_checkpoint")
        weights = root / "hf_adapter" / ADAPTER_WEIGHTS_FILE
        if not weights.is_file():
            raise BackendError(f"no adapter at {weights}", backend="mlx", operation="load_checkpoint")
        state = load_file(str(weights))
        _read_adapter(held, state, np, mx)
        if not optimizer:
            return
        blob = root / "mlx_optim.pkl"
        if not blob.is_file():
            raise BackendError(f"no optimizer state at {blob}", backend="mlx", operation="load_checkpoint")
        with open(blob, "rb") as handle_file:
            held.opt.state = pickle.load(handle_file)

    def _pass(self, handle: MlxHandle, data: List[Datum], loss_fn: str,
              loss_fn_config: Optional[Dict[str, float]], accumulate: bool):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_map

        if loss_fn not in _LOSS:
            raise BackendError(f"loss {loss_fn!r} is not served", backend="mlx", operation="forward_backward")
        try:
            if not accumulate:
                loss, rows = _batch_loss(handle.model, data, loss_fn, loss_fn_config)
                mx.eval(loss, rows)
                return float(loss), _wire(rows), _metrics(loss_fn, loss_fn_config)
            captured: Dict[str, Any] = {}

            def loss_of(model):
                loss, rows = _batch_loss(model, data, loss_fn, loss_fn_config)
                captured["rows"] = rows
                return loss

            loss, grads = nn.value_and_grad(handle.model, loss_of)(handle.model)
            mx.eval(loss, captured["rows"], grads)
        except BackendError:
            raise
        except Exception as exc:
            if _memory(exc):
                raise BackendError("out of memory", backend="mlx", operation="forward_backward", original_error=exc) from exc
            raise
        if handle.accum is None:
            handle.accum = grads
        else:
            handle.accum = tree_map(lambda left, right: left + right, handle.accum, grads)
        handle.passes += 1
        return float(loss), _wire(captured["rows"]), _metrics(loss_fn, loss_fn_config)


def _metrics(loss_fn: str, loss_fn_config: Optional[Dict[str, float]]) -> Dict[str, float]:
    if loss_fn != "ppo":
        return {}
    return clip_metrics(clip_thresholds(loss_fn, loss_fn_config))


def _grad_norm(grads) -> float:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    squares = [mx.sum(value * value) for _key, value in tree_flatten(grads)]
    norm = mx.sqrt(sum(squares))
    mx.eval(norm)
    return float(norm)


def _batch_loss(model, data: List[Datum], loss_fn: str, loss_fn_config: Optional[Dict[str, float]]):
    import mlx.core as mx

    total = mx.array(0.0)
    outputs = []
    keys = _CE_KEYS if loss_fn == "cross_entropy" else _RL_KEYS
    for datum in data:
        tokens = _tokens(datum)
        columns = {key: _column(datum, key, "forward_backward") for key in keys}
        width = len(tokens)
        for key, values in columns.items():
            if len(values) != width:
                raise BackendError(
                    f"{key} has length {len(values)} and the input has length {width}",
                    backend="mlx", operation="forward_backward",
                )
        logits = model(mx.array(tokens)[None])
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(columns["target_tokens"], dtype=mx.int32)
        chosen = logprobs[0, mx.arange(width), targets]
        if loss_fn == "cross_entropy":
            weights = mx.array(columns["weights"])
            loss = mx.sum(-chosen * weights)
        else:
            ratio = mx.exp(chosen - mx.array(columns["logprobs"]))
            advantage = mx.array(columns["advantages"])
            if loss_fn == "importance_sampling":
                loss = -mx.sum(ratio * advantage)
            else:
                low, high = clip_thresholds(loss_fn, loss_fn_config)
                clipped = mx.clip(ratio, low, high) * advantage
                loss = -mx.sum(mx.minimum(ratio * advantage, clipped))
        total = total + loss
        outputs.append(chosen)
    return total, outputs


def _wire(rows) -> List[Dict[str, Any]]:
    return [{"logprobs": {"data": [float(v) for v in row.tolist()], "shape": [int(row.shape[0])], "dtype": "float32"}}
            for row in rows]


def _token_logprobs(model, tokens: List[int], targets: List[int]) -> List[float]:
    import mlx.core as mx

    logits = model(mx.array(tokens)[None])
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    chosen = logprobs[0, mx.arange(len(tokens)), mx.array(targets, dtype=mx.int32)]
    mx.eval(chosen)
    return [float(v) for v in chosen.tolist()]


def _generate(model, prompt: List[int], max_tokens: int, temperature: float, stop_ids: set):
    import mlx.core as mx

    tokens = list(prompt)
    logprobs = []
    reason = "length"
    for _ in range(max_tokens):
        logits = model(mx.array(tokens)[None])[0, -1]
        if temperature == 0:
            nxt = int(mx.argmax(logits).item())
        else:
            nxt = int(mx.random.categorical(logits / temperature).item())
        chosen = logits[nxt] - mx.logsumexp(logits)
        mx.eval(chosen)
        logprobs.append(float(chosen.item()))
        tokens.append(nxt)
        if nxt in stop_ids:
            reason = "stop"
            break
    return tokens[len(prompt):], logprobs, reason


def _write_adapter(handle: MlxHandle, root: Path) -> None:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
    from safetensors.numpy import save_file

    spec = handle.spec
    if spec is None:
        raise BackendError("mlx model has no LoRA spec", backend="mlx", operation="save_checkpoint")
    tensors = {}
    modules = []
    for path, module in handle.model.named_modules():
        if not isinstance(module, (LoRALinear, LoRAEmbedding, LoRASwitchLinear)):
            continue
        stem = f"base_model.model.{path}"
        # mlx stores A as (in, rank) and B as (rank, out). PEFT stores A as (rank, in) and B as (out, rank).
        # safetensors writes a non-contiguous view as the base buffer, so the transpose has to be packed.
        tensors[f"{stem}.lora_A.weight"] = np.ascontiguousarray(np.array(module.lora_a).T)
        tensors[f"{stem}.lora_B.weight"] = np.ascontiguousarray(np.array(module.lora_b).T)
        modules.append(path.rsplit(".", 1)[-1])
    mx.eval(handle.model.parameters())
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
    (adapter / ADAPTER_CONFIG_FILE).write_text(json.dumps(config))


def _read_adapter(handle: MlxHandle, state: Dict[str, Any], np, mx) -> None:
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear

    for path, module in handle.model.named_modules():
        if not isinstance(module, (LoRALinear, LoRAEmbedding, LoRASwitchLinear)):
            continue
        stem = f"base_model.model.{path}"
        a = state.get(f"{stem}.lora_A.weight")
        b = state.get(f"{stem}.lora_B.weight")
        if a is None or b is None:
            raise BackendError(f"adapter is missing {stem}", backend="mlx", operation="load_checkpoint")
        module.lora_a = mx.array(np.array(a).T)
        module.lora_b = mx.array(np.array(b).T)
    mx.eval(handle.model.parameters())


# The registry of optimizer families the rest of the server names. Imported so a
# missing adamw here fails at import rather than at the first create.
assert "adamw" in OPTIMIZER_FAMILIES
