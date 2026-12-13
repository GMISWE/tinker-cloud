"""Tests that stop=[] sets ignore_eos=True on vLLM and SGLang sampling builders."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx

from training.backends.common.sampling.vllm_client import VllmGenerateClient
from training.backends.verl.backend import _to_vllm_sampling_params


def _load_sglang_client():
    path = Path(__file__).resolve().parents[3] / "training" / "backends" / "miles" / "sglang_client.py"
    spec = importlib.util.spec_from_file_location("sglang_client", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SGLangClient


SGLangClient = _load_sglang_client()


def _base_params(stop):
    return {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 64,
        "stop": stop,
    }


def test_vllm_client_stop_empty_sets_ignore_eos():
    client = VllmGenerateClient("http://unused", httpx.AsyncClient(), "automodel")

    req_empty = client.build_request(
        [1, 2, 3], _base_params([]), num_samples=1, prompt_logprobs=False, cache_salt="s"
    )
    assert req_empty["sampling_params"].get("ignore_eos") is True
    assert "stop" not in req_empty["sampling_params"]

    req_none = client.build_request(
        [1, 2, 3], _base_params(None), num_samples=1, prompt_logprobs=False, cache_salt="s"
    )
    assert "ignore_eos" not in req_none["sampling_params"]


def test_verl_to_vllm_sampling_params_stop_empty_sets_ignore_eos():
    sp_empty = _to_vllm_sampling_params(_base_params([]))
    assert sp_empty.get("ignore_eos") is True
    assert "stop" not in sp_empty

    sp_none = _to_vllm_sampling_params(_base_params(None))
    assert "ignore_eos" not in sp_none


def test_sglang_client_stop_empty_sets_ignore_eos():
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "output_ids": [4, 5],
        "meta_info": {
            "finish_reason": {"type": "length"},
            "output_token_logprobs": [[-0.1, 4], [-0.2, 5]],
        },
    }
    mock_http = MagicMock()
    mock_http.post = AsyncMock(return_value=mock_response)

    client = SGLangClient(base_url="http://unused", http=mock_http)

    asyncio.run(client.generate([1, 2, 3], _base_params([])))
    payload_empty = mock_http.post.call_args.kwargs["json"]
    assert payload_empty["sampling_params"].get("ignore_eos") is True
    assert "stop" not in payload_empty["sampling_params"]

    mock_http.post.reset_mock()
    asyncio.run(client.generate([1, 2, 3], _base_params(None)))
    payload_none = mock_http.post.call_args.kwargs["json"]
    assert "ignore_eos" not in payload_none["sampling_params"]
