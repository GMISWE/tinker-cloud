"""
SGLang Inference Client (Miles' rollout engine)

The SGLang /generate codec over a pooled httpx client (backends.http_pool):
Tinker sampling parameters in, tokens / logprobs / stop_reason out.
MilesBackend owns the pool and builds a codec per call on the client for the
endpoint the routing table resolved.
"""
import logging
from typing import Any, Dict, List, Optional

import httpx

from ..base import BackendError, SampleRequestError
from ..common.sampling.eos import ignores_eos

logger = logging.getLogger(__name__)


class SGLangClient:
    """
    The SGLang /generate codec for one router endpoint.

    Handles text generation with support for:
    - Input token IDs
    - Sampling parameters (temperature, top_p, max_tokens)
    - Prompt logprobs extraction with complete prompt scoring
    """

    def __init__(self, base_url: str, http: httpx.AsyncClient, timeout: float = 60.0):
        """
        Args:
            base_url: SGLang router URL (e.g., "http://router:8000")
            http: the pooled client for that URL (HttpClientPool.for_url)
            timeout: per-request total timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.generate_url = f"{self.base_url}/generate"
        self._http = http

    async def generate(
        self,
        input_ids: List[int],
        sampling_params: Dict[str, Any],
        prompt_logprobs: bool = False,
        lora_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate text completion from SGLang.

        Args:
            input_ids: List of input token IDs
            sampling_params: the validated SamplingParams dict (the API schema
                fills temperature / top_p; max_tokens is required there), with:
                - temperature, top_p, max_tokens (always present)
                - top_k: int, stop: list[str], stop_token_ids: list[int], seed: int
            prompt_logprobs: Whether to return prompt log probabilities

        Returns:
            Dict with:
                - tokens: List[int] - Generated token IDs
                - logprobs: List[float] - Log probabilities for generated tokens
                - text: Optional[str] - Generated text
                - stop_reason: str - "stop" or "length"
                - prompt_logprobs: Optional[List[Optional[float]]] - Prompt logprobs if requested

        Raises:
            SampleRequestError: stop=[] with stop_token_ids, which SGLang cannot honor
            BackendError: If SGLang aborted the request, or did not score every prompt token after the first
            httpx.HTTPError: If SGLang request fails
            ValueError: If response format is invalid
        """
        # Build request payload
        sgl_params: Dict[str, Any] = {
            "temperature": sampling_params["temperature"],
            "top_p": sampling_params["top_p"],
            "max_new_tokens": sampling_params["max_tokens"],
        }
        # Every documented Tinker sampling parameter is forwarded, none dropped.
        if sampling_params.get("top_k") is not None and int(sampling_params["top_k"]) > 0:
            sgl_params["top_k"] = int(sampling_params["top_k"])
        if sampling_params.get("stop"):
            sgl_params["stop"] = list(sampling_params["stop"])
        if ignores_eos(sampling_params):
            if sampling_params.get("stop_token_ids"):
                # SGLang's ignore_eos also skips stop_token_ids (Req._check_token_based_finish); vLLM and MLX keep them
                raise SampleRequestError(
                    "stop=[] with stop_token_ids is not supported on the miles backend: SGLang's ignore_eos also "
                    "skips stop_token_ids. Send stop=None to stop at EOS and those ids, or drop stop_token_ids",
                    backend="miles",
                )
            sgl_params["ignore_eos"] = True
        if sampling_params.get("stop_token_ids"):
            sgl_params["stop_token_ids"] = [int(t) for t in sampling_params["stop_token_ids"]]
        if sampling_params.get("seed") is not None:
            sgl_params["sampling_seed"] = int(sampling_params["seed"])
        payload = {
            "input_ids": input_ids,
            "sampling_params": sgl_params,
            "return_logprob": True,
        }

        # Multi-LoRA pool: route to the model's adapter (engine-side slot name).
        if lora_path is not None:
            payload["lora_path"] = lora_path

        # Request prompt logprobs if needed
        if prompt_logprobs:
            payload["logprob_start_len"] = 0
            logger.debug("Requesting prompt logprobs from SGLang")

        try:
            response = await self._http.post(self.generate_url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            sglang_output = response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"SGLang HTTP error {e.response.status_code}: {e.response.text}")
            raise
        except httpx.RequestError as e:
            logger.error(f"SGLang request error: {e}")
            raise

        # Extract tokens and logprobs from response
        try:
            meta_info = sglang_output["meta_info"]

            # Output tokens and logprobs
            # Format: [(logprob, token_id), ...]
            token_logprobs = meta_info["output_token_logprobs"]
            output_tokens = [item[1] for item in token_logprobs]
            output_logprobs = [item[0] for item in token_logprobs]

            # Build result
            # finish_reason lives in meta_info as {"type": "stop"|"length", ...}
            # (older builds: a top-level string).
            finish = meta_info.get("finish_reason", sglang_output.get("finish_reason"))
            finish_type = finish.get("type") if isinstance(finish, dict) else finish
            if finish_type == "abort":   # answered with 200 and the tokens generated so far
                raise BackendError(f"SGLang server {self.base_url} aborted the request: {finish!r}",
                                   backend="miles", operation="sample")
            result = {
                "tokens": output_tokens,
                "logprobs": output_logprobs,
                "text": sglang_output.get("text"),
                "stop_reason": "stop" if finish_type == "stop" else "length",
            }

            # Extract prompt logprobs if requested
            if prompt_logprobs:
                input_logprobs = meta_info.get("input_token_logprobs")

                # One entry per prompt token, position 0 = None (no logprob for
                # the first token), matching the NeMo RL backend. SGLang has
                # emitted the prompt entries with or without a leading None
                # sentinel; normalise both to the same shape.
                normalized = self._normalize_logprob_entries(input_logprobs)
                tail = normalized[1:] if normalized and normalized[0] is None else normalized
                if input_logprobs is None or len(tail) != len(input_ids) - 1 or None in tail:
                    raise BackendError(
                        f"SGLang server {self.base_url} returned {len(normalized)} prompt logprob entries but "
                        f"did not score all of the {len(input_ids)} prompt tokens",
                        backend="miles", operation="sample",
                    )
                result["prompt_logprobs"] = [None] + tail

            logger.debug(f"Generated {len(output_tokens)} tokens from SGLang")
            return result

        except (KeyError, IndexError, TypeError) as e:
            logger.error(f"Failed to parse SGLang response: {e}")
            logger.error(f"SGLang response: {sglang_output}")
            raise ValueError(f"Invalid SGLang response format: {e}") from e

    @staticmethod
    def _normalize_logprob_entries(entries: List[Any]) -> List[Optional[float]]:
        """Convert SGLang token logprob records into a flat list of floats/None.

        Historically SGLang has emitted formats such as:
        - [None, (-0.1, 123, \"a\"), ...]
        - [(-0.2, 456), ...]
        We only care about the first element (the logprob) and preserve None sentinels.
        """
        normalized: List[Optional[float]] = []
        for entry in entries or []:
            raw: Any = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
            if raw is None or isinstance(raw, (list, tuple)):
                normalized.append(None)
                continue
            try:
                normalized.append(float(raw))
            except (TypeError, ValueError):
                normalized.append(None)
        return normalized
