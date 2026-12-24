"""
Megatron-LM inference server codec: POST /v1/completions over a pooled httpx client.

One request per sample(). The prompt goes as token ids, once per wanted sequence: the server has no `n`, and seeds
prompt i with seed + i. Closing the connection aborts the generation. A choice carries `generation_token_ids`,
`generation_log_probs` and `finish_reason`; with `echo` its `logprobs.token_logprobs` leads with the prompt's.
"""
from typing import Any, Dict, List, Optional

import httpx
import orjson

from ...base import BackendError, SampleRequestError
from .eos import ignores_eos
from .vllm_client import CLAMPED_LOGPROB, unclamp

SEED_RANGE = 2 ** 63   # the server takes a nonnegative int64; the API takes a uint64


class MegatronGenerateClient:
    """The completions codec for one server URL; `backend` names the caller in errors."""

    def __init__(self, base_url: str, http: httpx.AsyncClient, backend: str):
        self.base_url = base_url.rstrip("/")
        self._http = http
        self.backend = backend

    @staticmethod
    def refuse_unserved(token_ids: List[int], sampling_params: Dict[str, Any], vocab_size: int, topk_logprobs: int,
                        backend: str) -> None:
        """Raises SampleRequestError for a request the engine would serve wrongly or not survive. The caller runs it
        before it hands the GPUs to the engine. `topk_logprobs`: the larger of the request's two top-k counts."""
        def refuse(text: str) -> SampleRequestError:
            return SampleRequestError(f"the megatron sampler {text}", backend=backend)

        if topk_logprobs:
            raise refuse("does not serve top-k logprobs")   # its server names a top-k token by its text, not its id
        if any(isinstance(s, str) for s in sampling_params.get("stop") or ()):
            # the engine compares token ids: "\n\n" inside the token ".\n\n" would not stop it
            raise refuse("takes stop sequences as token ids, not strings")
        if max(token_ids) >= vocab_size:
            # the embedding lookup would index past its table on the GPU, which ends the engine and the trainer beside it
            raise refuse(f"got token id {max(token_ids)}, past the model's vocabulary of {vocab_size}")

    @staticmethod
    def build_request(token_ids: List[int], sampling_params: Dict[str, Any], num_samples: int,
                      prompt_logprobs: bool) -> Dict[str, Any]:
        """The validated API SamplingParams (temperature, top_p, max_tokens always present) as one request."""
        body: Dict[str, Any] = {
            "prompt": [list(token_ids)] * num_samples,
            "max_tokens": int(sampling_params["max_tokens"]),
            "temperature": float(sampling_params["temperature"]),
            "top_p": float(sampling_params["top_p"]),
            "top_k": max(0, int(sampling_params.get("top_k") or 0)),   # 0: no top-k
            "logprobs": 0,   # the sampled token's only
            "echo": prompt_logprobs,
            "ignore_eos": ignores_eos(sampling_params),
            "include_stop_str_in_output": True,
        }
        if sampling_params.get("stop_token_ids"):
            body["stop_token_ids"] = [int(t) for t in sampling_params["stop_token_ids"]]
        if sampling_params.get("seed") is not None:
            body["seed"] = int(sampling_params["seed"]) % SEED_RANGE
        return body

    def _error(self, text: str) -> BackendError:
        return BackendError(f"Megatron server {self.base_url} {text}", backend=self.backend, operation="sample")

    def parse_response(self, body: Dict[str, Any], token_ids: List[int], num_samples: int,
                       prompt_logprobs: bool) -> Dict[str, Any]:
        choices = sorted(body["choices"], key=lambda c: c["index"])
        if len(choices) != num_samples:
            raise self._error(f"returned {len(choices)} of {num_samples} sequences")
        rows = []
        for choice in choices:
            tokens, logprobs = choice["generation_token_ids"], choice["generation_log_probs"]
            if len(tokens) != len(logprobs):
                raise self._error(f"returned {len(tokens)} tokens but {len(logprobs)} logprobs")
            if any(lp <= CLAMPED_LOGPROB for lp in logprobs):   # no draw has probability 0: the logits were NaN
                raise self._error("returned a sampled token with no probability")
            rows.append({"tokens": tokens, "logprobs": logprobs, "finish_reason": choice["finish_reason"]})
        scored: Optional[List[Optional[float]]] = None
        if prompt_logprobs:
            echoed = choices[0]["logprobs"]["token_logprobs"][:len(token_ids)]
            if len(echoed) != len(token_ids) or None in echoed[1:]:
                raise self._error(f"did not score all of the {len(token_ids)} prompt tokens")
            scored = [None] + [unclamp(v) for v in echoed[1:]]
        return {"rows": rows, "prompt_logprobs": scored, "topk_prompt_logprobs": None}

    async def generate(self, token_ids: List[int], sampling_params: Dict[str, Any], num_samples: int,
                       prompt_logprobs: bool, cache_salt: str, topk_sample_logprobs: int = 0,
                       topk_prompt_logprobs: int = 0, model: Optional[str] = None) -> Dict[str, Any]:
        """A request `refuse_unserved` let through, so without top-k. `cache_salt` is not sent: the engine runs
        without a prefix cache."""
        body = self.build_request(token_ids, sampling_params, num_samples, prompt_logprobs)
        try:
            response = await self._http.post(f"{self.base_url}/v1/completions", json=body)
        except httpx.TransportError as e:
            raise self._error(f"unreachable: {e}") from e
        if response.status_code == 400:   # the request can never run: a BlockOverflowError needs more than the whole cache
            raise SampleRequestError(f"the megatron sampler refused the request: {response.text[:300]} (for a "
                                     "BlockOverflowError lower max_tokens or raise megatron_kv_cache_gb)", backend=self.backend)
        if response.status_code != 200:
            raise self._error(f"returned {response.status_code}: {response.text[:300]}")
        try:
            answer = orjson.loads(response.content)
        except orjson.JSONDecodeError as e:   # Python's json writes a NaN or an infinity, which JSON has not
            raise self._error(f"returned a body that is not JSON: {e}") from e
        return self.parse_response(answer, token_ids, num_samples, prompt_logprobs)
