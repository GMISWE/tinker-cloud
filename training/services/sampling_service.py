"""
Sampling Service - Business Logic for Model Sampling

Backend-agnostic orchestration only: resolves the target model and delegates
to TrainingBackend.sample() / prepare_for_generation(). All backend specifics
(SGLang HTTP for Miles, batched Policy.generate() for NeMo RL) live in the
backend implementations (001 review P2).
"""
import logging
import uuid
from typing import Dict, Any, List, Optional

from ..backends.base import BackendHandle, TrainingBackend

logger = logging.getLogger(__name__)



def _check_sample_request(
    handle, prompt_tokens, sampling_params, topk_sample_logprobs: int = 0, topk_prompt_logprobs: int = 0,
) -> None:
    """Typed rejection before the engine sees the request.

    `max_tokens` must be stated (pydantic already requires it when
    sampling_params is present; this covers an absent sampling_params), and
    prompt + max_tokens must fit the engine context the backend recorded on
    its handle at create_model. Unknown context (None) is not checked. A
    top-k above the engine's per-position cap (handle.max_topk_logprobs) is
    refused the same way; an unknown cap (None) is not checked.
    """
    from ..backends.base import SampleRequestError

    backend = handle.backend_type
    max_tokens = (sampling_params or {}).get("max_tokens")
    if max_tokens is None:
        raise SampleRequestError("sampling_params.max_tokens is required", backend=backend)
    ctx = handle.context_length
    if ctx is not None and len(prompt_tokens) + int(max_tokens) > ctx:
        raise SampleRequestError(
            f"prompt_len {len(prompt_tokens)} + max_tokens {int(max_tokens)} = "
            f"{len(prompt_tokens) + int(max_tokens)} exceeds the model context {ctx}",
            backend=backend,
        )
    cap = handle.max_topk_logprobs
    if cap is not None:
        for name, k in (("topk_sample_logprobs", topk_sample_logprobs),
                        ("topk_prompt_logprobs", topk_prompt_logprobs)):
            if k > cap:
                raise SampleRequestError(f"{name} {k} exceeds the engine cap {cap}", backend=backend)


def _mask_prompt_prefix(result: Dict[str, Any], prompt_len: int, last_n: Optional[int]) -> None:
    """prompt_logprobs_last_n: only the last N prompt positions keep their
    scores; every earlier entry of prompt_logprobs and topk_prompt_logprobs is
    None (position 0 already is). Applied here so every backend honors it; the
    router has checked 1 <= N <= prompt_len - 1."""
    if last_n is None:
        return
    cut = prompt_len - last_n
    for key in ("prompt_logprobs", "topk_prompt_logprobs"):
        rows = result.get(key)
        if rows is not None:
            result[key] = [None] * cut + list(rows[cut:])

class SamplingService:
    """Service for model sampling via the backend's inference engine."""

    def __init__(self, backend: TrainingBackend):
        self.backend = backend

    async def _target_handle(
        self, training_clients: Dict[str, Dict[str, Any]], model_id: Optional[str], base_model: Optional[str],
    ) -> BackendHandle:
        """The model's handle, or for a base-model sampler (model_id None) the backend's handle
        for that base model; the router accepted only a base model the backend serves."""
        if model_id is None and base_model is not None:
            return await self.backend.base_model_handle(base_model)
        return self._resolve_handle(training_clients, model_id)

    def _resolve_handle(
        self,
        training_clients: Dict[str, Dict[str, Any]],
        model_id: Optional[str],
    ) -> BackendHandle:
        """Return the target model's backend handle. The router resolves the
        model (sampler -> owning model, or tinker:// path); there is no
        fallback to an arbitrary model."""
        if not model_id:
            raise RuntimeError("sampling request did not resolve to a model")
        if model_id not in training_clients:
            raise RuntimeError(f"Sampler's model {model_id} no longer exists")
        handle = training_clients[model_id].get("backend_handle")
        if handle is None:
            raise RuntimeError(f"No backend handle for model {model_id}")
        return handle

    async def async_sample(
        self,
        request_id: str,
        prompt_tokens: List[int],
        num_samples: int,
        sampling_params: Optional[Dict[str, Any]],
        prompt_logprobs: bool,
        training_clients: Dict[str, Dict[str, Any]],
        pinned_version: Optional[int],   # None: an unpinned sampler; no default, a caller that forgets the pin is an error
        model_id: Optional[str] = None,
        base_model: Optional[str] = None,
        topk_sample_logprobs: int = 0,
        topk_prompt_logprobs: int = 0,
        prompt_logprobs_last_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Async sampling for a single prompt.

        `pinned_version` (BUG-015): weight version the requesting sampler was
        created at; backends route pinned logprob reads off the live engine.
        `model_id`: the sampler's owning model (multi-tenant routing); `base_model`
        instead: a base-model sampler, served with no adapter.
        `topk_*` = k > 0 ask the backend for the k most likely tokens per
        position; `prompt_logprobs_last_n` masks the prompt scores before the
        last N positions to None (the router validated it).

        Returns:
            Dict with sequences and optional prompt_logprobs / topk_prompt_logprobs

        Raises:
            RuntimeError: If no model with RolloutManager found
            BackendError: If the inference engine is unavailable
        """
        handle = await self._target_handle(training_clients, model_id, base_model)
        _check_sample_request(handle, prompt_tokens, sampling_params, topk_sample_logprobs, topk_prompt_logprobs)
        logger.info(f"[{request_id}] Async sampling for {handle.model_id}")
        result = await self.backend.sample(
            handle=handle,
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            num_samples=num_samples,
            sampling_params=sampling_params,
            prompt_logprobs=prompt_logprobs,
            pinned_version=pinned_version,
            topk_sample_logprobs=topk_sample_logprobs,
            topk_prompt_logprobs=topk_prompt_logprobs,
        )
        _mask_prompt_prefix(result, len(prompt_tokens), prompt_logprobs_last_n)
        return result

    async def sync_sample(
        self,
        request_id: str,
        prompts: List[List[int]],
        num_samples: int,
        sampling_params: Optional[Dict[str, Any]],
        training_clients: Dict[str, Dict[str, Any]],
        pinned_version: Optional[int],   # None: an unpinned sampler; no default, a caller that forgets the pin is an error
        model_id: Optional[str] = None,
        base_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synchronous sampling over multiple prompts on `model_id`, or on `base_model`
        with no adapter (a base-model sampler).

        Returns:
            Dict with sequences list (num_samples per prompt, flattened)
        """
        handle = await self._target_handle(training_clients, model_id, base_model)
        logger.info(f"[{request_id}] Sampling {num_samples} sequences")

        for prompt_tokens in prompts:
            _check_sample_request(handle, prompt_tokens, sampling_params)

        all_sequences = []
        for prompt_tokens in prompts:
            result = await self.backend.sample(
                handle=handle,
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                num_samples=num_samples,
                sampling_params=sampling_params,
                prompt_logprobs=False,
                pinned_version=pinned_version,
            )
            all_sequences.extend(result["sequences"])

        logger.info(f"[{request_id}] Sampling completed")
        return {"sequences": all_sequences}

    async def create_sampling_client(
        self,
        request_id: str,
        model_path: Optional[str],
        training_clients: Dict[str, Dict[str, Any]],
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a sampling client bound to `model_id` (named by model_path).

        Returns:
            Dict with sampling_client_id, model_path, status
        """
        resolved_model_path = model_path or f"tinker://{model_id}"
        handle = self._resolve_handle(training_clients, model_id)
        logger.info(f"[{request_id}] Creating sampling client for {resolved_model_path}")

        await self.backend.prepare_for_generation(handle)

        sampling_client_id = f"sampler_{uuid.uuid4().hex[:8]}"
        logger.info(f"[{request_id}] Sampling client created: {sampling_client_id}")
        return {
            "sampling_client_id": sampling_client_id,
            "model_path": resolved_model_path,
            "status": "ready",
        }
