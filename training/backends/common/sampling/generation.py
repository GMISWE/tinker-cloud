"""
Per-request sampling over the vLLM workers' HTTP servers (specs/019, D15, D21).

Every sample() is one /tinkercloud/v1/generate request (the fork's flat-logprob
route beside vLLM's /inference/v1/generate) to the next data-parallel leader of the model, taken from the routing table with a
pooled client, the same shape as Miles over its SGLang router. The request
carries the full SamplingParams (n = num_samples, vLLM seeds child i with
seed + i) and a cache salt keyed on the weight version the engine holds, so
a block computed by earlier weights is never reused. Cancelling the sample
task closes the request; the worker aborts the generation. The handle's
backend_type names the caller in errors.
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional

from ....core import routing
from ...base import BackendError
from ...http_pool import HttpClientPool
from .vllm_client import VllmControlClient
from .vllm_client import VllmGenerateClient

logger = logging.getLogger(__name__)


def cache_salt_for(handle: Any) -> str:
    """Prefix-cache namespace of the weights the engine holds right now."""
    return f"{handle.model_id}@{handle.generation_synced_version}"


def next_leader_url(handle: Any) -> str:
    """Round-robin over the model's published DP-leader servers."""
    try:
        endpoint = routing.table.endpoint_for(handle.model_id)
    except routing.RoutingError as e:
        raise BackendError(
            "vLLM workers not available", backend=handle.backend_type, operation="sample",
        ) from e
    url = endpoint.base_urls[handle.next_leader % len(endpoint.base_urls)]
    handle.next_leader += 1
    return url


async def sample_over_http(
    handle: Any,
    pool: HttpClientPool,
    request_id: str,
    prompt_tokens: List[int],
    num_samples: int,
    sampling_params: Dict[str, Any],
    prompt_logprobs: bool,
    topk_sample_logprobs: int = 0,
    topk_prompt_logprobs: int = 0,
    model: Optional[str] = None,
    client_class: Any = VllmGenerateClient,
) -> Dict[str, Any]:
    """`model`: the name the server knows the weights by, when it holds several (R14)."""
    url = next_leader_url(handle)
    client = client_class(url, pool.for_url(url), handle.backend_type)
    out = await client.generate(
        token_ids=prompt_tokens,
        sampling_params=sampling_params,
        num_samples=num_samples,
        prompt_logprobs=prompt_logprobs,
        cache_salt=cache_salt_for(handle),
        topk_sample_logprobs=topk_sample_logprobs,
        topk_prompt_logprobs=topk_prompt_logprobs,
        model=model,
    )
    tokenizer = handle.tokenizer
    sequences = []
    for row in out["rows"]:
        seq = {
            "tokens": row["tokens"],
            "logprobs": row["logprobs"],
            "text": tokenizer.decode(row["tokens"]),
            # vLLM stops at the token that completes a stop string or stop id;
            # tokens are returned as generated (S4), text = decode(tokens).
            "stop_reason": "stop" if row["finish_reason"] == "stop" else "length",
        }
        if topk_sample_logprobs:
            seq["topk_sample_logprobs"] = row["topk_logprobs"]
        sequences.append(seq)
    logger.info(
        "[%s] vLLM generate on %s: %d rows, avg %.0f tokens/row",
        request_id, url, len(sequences),
        sum(len(s["tokens"]) for s in sequences) / max(len(sequences), 1),
    )
    result = {"sequences": sequences, "prompt_logprobs": out["prompt_logprobs"]}
    if topk_prompt_logprobs:
        result["topk_prompt_logprobs"] = out["topk_prompt_logprobs"]
    return result


def _leader_urls(handle: Any) -> tuple:
    endpoint = routing.table.endpoint_for(handle.model_id)
    return tuple(endpoint.base_urls)


async def update_weights_over_http(handle: Any, pool: HttpClientPool) -> list:
    """Every leader receives the trainer's broadcast at once (one NCCL
    collective); returns each leader's ok flag in leader order."""
    clients = [VllmControlClient(u, pool.for_url(u), handle.backend_type) for u in _leader_urls(handle)]
    return list(await asyncio.gather(*(c.update_weights_from_collective() for c in clients)))


async def reset_prefix_cache_over_http(handle: Any, pool: HttpClientPool) -> None:
    clients = [VllmControlClient(u, pool.for_url(u), handle.backend_type) for u in _leader_urls(handle)]
    await asyncio.gather(*(c.reset_prefix_cache() for c in clients))
