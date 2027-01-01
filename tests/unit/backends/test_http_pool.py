"""backends.http_pool: one persistent client per URL, reused across requests;
backends.miles.sglang_client: the /generate codec on top of it."""
import asyncio
import json

import httpx
import pytest

from tinkercloud.training.backends.base import BackendError, SampleRequestError
from tinkercloud.training.backends.http_pool import HttpClientPool
from tinkercloud.training.backends.miles.sglang_client import SGLangClient


def _sglang_transport(hits):
    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        assert request.url.path == "/generate"
        return httpx.Response(200, json={
            "text": "x",
            "meta_info": {
                "output_token_logprobs": [[-0.5, 7], [-0.25, 8]],
                "finish_reason": {"type": "stop"},
            },
        })
    return httpx.MockTransport(handler)


def _recording_transport(sent):
    """A router's /generate that keeps each request's JSON body and answers one token, ended by length."""
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.read()))
        return httpx.Response(200, json={"meta_info": {"output_token_logprobs": [[-1.0, 3]], "finish_reason": {"type": "length"}}})
    return httpx.MockTransport(handler)


def test_pool_returns_one_client_per_url():
    pool = HttpClientPool(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    a1 = pool.for_url("http://a:1")
    a2 = pool.for_url("http://a:1/")
    b = pool.for_url("http://b:2")
    assert a1 is a2 and a1 is not b
    assert len(pool) == 2
    asyncio.run(pool.aclose())
    assert len(pool) == 0 and a1.is_closed and b.is_closed


def test_pool_applies_limits_and_timeout_to_its_clients():
    pool = HttpClientPool(max_connections=3, keepalive_expiry=2.0,
                          timeout=httpx.Timeout(connect=5.0, read=None, write=None, pool=None),
                          transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    c = pool.for_url("http://a:1")
    assert pool._limits == httpx.Limits(max_connections=3, max_keepalive_connections=64, keepalive_expiry=2.0)
    assert c.timeout.connect == 5.0 and c.timeout.read is None
    asyncio.run(pool.aclose())


def test_generate_reuses_the_pooled_connection():
    hits = []
    pool = HttpClientPool(transport=_sglang_transport(hits))
    client = SGLangClient("http://router:30000", pool.for_url("http://router:30000"))
    params = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 2}

    async def main():
        r1 = await client.generate([1, 2, 3], params)
        r2 = await client.generate([1, 2, 3], params)
        return r1, r2

    r1, r2 = asyncio.run(main())
    assert r1["tokens"] == [7, 8] and r1["logprobs"] == [-0.5, -0.25] and r1["stop_reason"] == "stop"
    assert r2 == r1
    assert hits == ["router", "router"]
    assert client._http.is_closed is False  # persistent between calls, not per-request
    asyncio.run(pool.aclose())
    assert client._http.is_closed


def test_client_forwards_every_sampling_param():
    sent = []
    pool = HttpClientPool(transport=_recording_transport(sent))
    c = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    params = {"temperature": 0.7, "top_p": 0.9, "max_tokens": 5, "top_k": 40,
              "stop": ["\n"], "stop_token_ids": [2], "seed": 11}
    out = asyncio.run(c.generate([5], params, lora_path="slot_3"))
    (seen,) = sent
    assert seen["sampling_params"] == {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 5,
                                       "top_k": 40, "stop": ["\n"], "stop_token_ids": [2], "sampling_seed": 11}
    assert seen["lora_path"] == "slot_3" and seen["return_logprob"] is True
    assert out["stop_reason"] == "length"
    assert "prompt_logprobs" not in out and "logprob_start_len" not in seen
    asyncio.run(pool.aclose())


def test_an_empty_stop_list_turns_eos_off_and_none_keeps_it():
    """Catches stop=[] read as no stop at all: the SDK's empty list means generate to max_tokens, and SGLang still
    stops at EOS unless the request sets ignore_eos. Catches it set for None too, which would turn EOS off for
    every default sample."""
    sent = []
    pool = HttpClientPool(transport=_recording_transport(sent))
    c = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    for stop in ([], None):
        asyncio.run(c.generate([5], {"temperature": 1.0, "top_p": 1.0, "max_tokens": 5, "stop": stop}))
    asyncio.run(pool.aclose())
    empty, default = (body["sampling_params"] for body in sent)
    assert empty["ignore_eos"] is True
    assert "ignore_eos" not in default


def test_an_empty_stop_list_with_stop_token_ids_is_refused():
    """Catches stop=[] with stop_token_ids sent to SGLang: its ignore_eos skips stop_token_ids too, so the sample
    runs past them to max_tokens, where vLLM and MLX stop at them."""
    sent = []
    pool = HttpClientPool(transport=_recording_transport(sent))
    c = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    with pytest.raises(SampleRequestError, match="stop_token_ids"):
        asyncio.run(c.generate([5], {"temperature": 1.0, "top_p": 1.0, "max_tokens": 5, "stop": [],
                                     "stop_token_ids": [2]}))
    asyncio.run(pool.aclose())
    assert sent == []


@pytest.mark.parametrize("prompt,meta", [
    pytest.param([5, 6, 7], {"input_token_logprobs": [[None, 5, None], [-0.5, 6, None], [None, 7, None]]},
                 id="unscored-token-is-not-zero"),
    pytest.param([5, 6, 7], {"input_token_logprobs": [None, [-0.5, 6]]}, id="short-prompt"),
    pytest.param([5, 6], {"input_token_logprobs": [None, [-0.5, 6], [-0.9, 7]]}, id="long-prompt"),
    pytest.param([5], {}, id="missing-is-not-an-empty-singleton"),
])
def test_an_unscored_sglang_prompt_is_refused(prompt, meta):
    """A router must score every prompt token after the first, not invent values or return a partial list."""
    meta = {"output_token_logprobs": [[-1.0, 3]], **meta}
    pool = HttpClientPool(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"meta_info": meta})))
    client = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    try:
        with pytest.raises(BackendError, match=f"SGLang server http://r:1 .*{len(prompt)} prompt tokens"):
            asyncio.run(client.generate(prompt, {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1},
                                        prompt_logprobs=True))
    finally:
        asyncio.run(pool.aclose())


@pytest.mark.parametrize("prompt,entries,expected", [
    pytest.param([5, 6, 7], [[None, 5, None], [-0.5, 6, None], [0.0, 7, None]], [None, -0.5, 0.0],
                 id="one-record-per-token"),
    pytest.param([5, 6], [[-0.5, 6]], [None, -0.5], id="no-leading-sentinel"),
    pytest.param([5], [[None, 5, None]], [None], id="singleton-sentinel"),
    pytest.param([5], [], [None], id="singleton-without-sentinel"),
])
def test_sglang_prompt_logprobs_keep_both_sentinel_forms(prompt, entries, expected):
    """Keep the wire record formats the codec normalizes, including a prompt with no scoreable tokens."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.read()))
        return httpx.Response(200, json={"meta_info": {
            "output_token_logprobs": [[-1.0, 3]], "input_token_logprobs": entries,
        }})

    pool = HttpClientPool(transport=httpx.MockTransport(handler))
    client = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    try:
        result = asyncio.run(client.generate(prompt, {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1},
                                             prompt_logprobs=True))
        assert result["prompt_logprobs"] == expected
        assert sent[0]["logprob_start_len"] == 0
    finally:
        asyncio.run(pool.aclose())


@pytest.mark.parametrize("finish", [{"type": "abort", "message": "Aborted"}, "abort"])
def test_a_request_sglang_aborted_is_an_error(finish):
    """An aborted request answers 200 with the tokens it had, and the client returned them as a sequence that
    had reached max_tokens."""
    pool = HttpClientPool(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={
        "meta_info": {"output_token_logprobs": [[-1.0, 3]], "finish_reason": finish}})))
    c = SGLangClient("http://r:1", pool.for_url("http://r:1"))
    with pytest.raises(BackendError, match="http://r:1 aborted the request"):
        asyncio.run(c.generate([5], {"temperature": 1.0, "top_p": 1.0, "max_tokens": 5}))
    asyncio.run(pool.aclose())
