"""The vLLM sampling params the verl backend sends for a Tinker sample."""
from tinkercloud.training.backends.verl.backend import _to_vllm_sampling_params


def test_an_empty_stop_list_turns_eos_off_and_none_keeps_it():
    """Catches stop=[] read as no stop at all: the SDK's empty list means generate to max_tokens, and vLLM still
    stops at EOS unless the request sets ignore_eos. Catches it set for None too, which would turn EOS off for
    every default sample."""
    params = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8}
    assert _to_vllm_sampling_params({**params, "stop": []})["ignore_eos"] is True
    assert "ignore_eos" not in _to_vllm_sampling_params({**params, "stop": None})


def test_an_empty_stop_list_keeps_stop_token_ids():
    """Catches stop_token_ids dropped with stop=[], as SGLang's ignore_eos drops them: vLLM ends a sample at them
    whatever ignore_eos is, so the same request stops at them on every vLLM backend and on MLX."""
    out = _to_vllm_sampling_params({"temperature": 1.0, "top_p": 1.0, "max_tokens": 8, "stop": [], "stop_token_ids": [2]})
    assert (out["ignore_eos"], out["stop_token_ids"]) == (True, [2])


def test_a_wire_seed_past_vllms_int64_is_sent_in_range():
    """Catches a uint64 seed sent as it is: vLLM keeps it in an int64 array, and the OverflowError ends the engine."""
    params = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8}
    assert 0 <= _to_vllm_sampling_params({**params, "seed": 2**64 - 1})["seed"] < 2**63 - 2**32
    assert _to_vllm_sampling_params({**params, "seed": 11})["seed"] == 11
