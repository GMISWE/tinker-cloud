"""The vLLM sampling params the verl backend sends for a Tinker sample."""
from tinkercloud.training.backends.verl.backend import _to_vllm_sampling_params


def test_an_empty_stop_list_turns_eos_off_and_none_keeps_it():
    """Catches stop=[] read as no stop at all: the SDK's empty list means generate to max_tokens, and vLLM still
    stops at EOS unless the request sets ignore_eos. Catches it set for None too, which would turn EOS off for
    every default sample."""
    params = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8}
    assert _to_vllm_sampling_params({**params, "stop": []})["ignore_eos"] is True
    assert "ignore_eos" not in _to_vllm_sampling_params({**params, "stop": None})
