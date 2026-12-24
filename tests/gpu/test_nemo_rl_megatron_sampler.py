"""The nemo_rl backend with `NEMORL_SAMPLER=megatron` through the tinker SDK and this tree's own server, on
Qwen2.5-0.5B with a LoRA: a sampled logprob has the trainer's bits, and what the sampling parameters mean.

Needs 2 GPUs, nemo_rl, and the model in the HF cache; starts its own Ray instance and its own servers.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_megatron_sampler.py -s -v
"""
import json
import math
import os
import re
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl", reason="needs the nemo_rl training env")
import requests
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs 2 GPUs", allow_module_level=True)

from tests.conformance.conftest import API_KEY, REPO_ROOT

from .conftest import unload
from .megatron_sampler_checks import (
    SERVER, as_input, ask, ce_datum, check_a_sample_inside_a_step, check_long_prompts_and_a_full_kv_cache,
    check_same_bits_after_each_sync, random_tokens, trainer_logprobs)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
KV_BYTES_PER_TOKEN = 24 * 2 * 2 * 64 * 2   # layers, key and value, heads, head width, bytes of a bf16


def check_seeds(sampler):
    """Catches a draw that depends on the batch, and a seed that is ignored."""
    prompt = random_tokens(10, 20)
    params = dict(max_tokens=48, temperature=1.5, stop=[])
    alone = ask(sampler, prompt, seed=5, **params).result().sequences[0].tokens
    beside = [ask(sampler, random_tokens(20 + i, 30 + i), seed=100 + i, **params) for i in range(16)]
    again = ask(sampler, prompt, seed=5, **params)
    other = ask(sampler, prompt, seed=6, **params)
    for future in beside:
        future.result()
    assert again.result().sequences[0].tokens == alone
    assert other.result().sequences[0].tokens != alone
    largest = [ask(sampler, prompt, num_samples=2, seed=2**64 - 1, **params).result().sequences for _ in range(2)]
    assert [s.tokens for s in largest[0]] == [s.tokens for s in largest[1]]


def check_temperatures(client, sampler):
    """Catches the untempered logprob returned at another temperature, and a temperature 0 that draws."""
    prompt = client.get_tokenizer().encode("My favourite thing about the city of")
    cold = [ask(sampler, prompt, num_samples=100, seed=1000 * i, max_tokens=1, temperature=0.5, stop=[]) for i in range(3)]
    tempered = {s.tokens[0]: s.logprobs[0] for future in cold for s in future.result().sequences}
    tokens = sorted(tempered)
    raw = {t: row[-1] for t, row in zip(tokens, trainer_logprobs(client, [prompt + [t] for t in tokens]), strict=True)}
    assert len(tokens) > 3
    # at temperature 0.5 a difference of two logprobs is twice the one at 1, and the probabilities still add up to 1
    first = tokens[0]
    for t in tokens[1:]:
        assert tempered[t] - tempered[first] == pytest.approx(2 * (raw[t] - raw[first]), abs=1e-3)
    assert 0.8 < sum(math.exp(lp) for lp in tempered.values()) < 1.001

    greedy = ask(sampler, prompt, max_tokens=24, temperature=0.0, stop=[]).result().sequences[0].tokens
    best = trainer_logprobs(client, [prompt + greedy])[0][-24:]
    # at each position the greedy token is at least as likely as every token drawn there at temperature 1
    drawn = [ask(sampler, prompt + greedy[:i], num_samples=32, seed=i, max_tokens=1, stop=[]) for i in range(24)]
    for i, future in enumerate(drawn):
        assert best[i] >= max(s.logprobs[0] for s in future.result().sequences), f"position {i}"


def check_refusals(sampler):
    """Catches a stop string or a top-k request served without what it asked for, and an unknown token id."""
    from tinker import types
    prompt = as_input(random_tokens(12, 8))
    params = types.SamplingParams(max_tokens=4)
    with pytest.raises(Exception, match="stop sequences as token ids") as stop:
        ask(sampler, random_tokens(12, 8), stop=["\n"]).result()
    with pytest.raises(Exception, match="(?i)top.?k") as sample_top:
        sampler.sample(prompt=prompt, num_samples=1, sampling_params=params, topk_sample_logprobs=2).result()
    with pytest.raises(Exception, match="(?i)top.?k") as prompt_top:
        sampler.sample(prompt=prompt, num_samples=1, sampling_params=params, include_prompt_logprobs=True,
                       topk_prompt_logprobs=2).result()
    with pytest.raises(Exception, match="past the model's vocabulary") as unknown:   # sent on, it ends the engine
        ask(sampler, [200000, 5, 6]).result()
    for error in (stop, sample_top, prompt_top, unknown):
        print(f"[refused] {error.value}", flush=True)
        assert "400" in str(error.value)
    assert ask(sampler, random_tokens(12, 8)).result().sequences[0].tokens   # the model still serves


def test_a_sampled_logprob_has_the_trainers_bits_and_the_parameters_mean_what_they_say(live_sdk):
    service = live_sdk("nemo_rl", **SERVER)
    client = service.create_lora_training_client(base_model=MODEL, rank=8)
    try:
        sampler = check_same_bits_after_each_sync(client)
        check_seeds(sampler)
        check_temperatures(client, sampler)
        check_refusals(sampler)
        sampler = check_a_sample_inside_a_step(client)
        check_long_prompts_and_a_full_kv_cache(client, sampler, prompt_tokens=9000, num_requests=96, new_tokens=3000,
                                               kv_bytes_per_token=KV_BYTES_PER_TOKEN)
    finally:
        unload(live_sdk.servers[-1], client.model_id)


def test_the_sampling_contract_gate_passes(live_sdk, tmp_path):
    """Catches a break of what the gate holds on every backend: the stop token returned, stop=[] past the
    end-of-text token, complete prompt logprobs, and the context limit."""
    live_sdk("nemo_rl", **SERVER)
    out = tmp_path / "gate.json"
    run = subprocess.run(
        [sys.executable, "scripts/gates/g_sampling_contract.py", "--base-model", MODEL, "--rank", "8",
         "--stop-strings-refused", "--out", str(out)],
        cwd=REPO_ROOT, timeout=900, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "TINKER_BASE_URL": live_sdk.servers[-1].base_url, "TINKER_API_KEY": API_KEY})
    print(run.stdout[-12000:], flush=True)
    assert run.returncode == 0
    result = json.loads(out.read_text())
    assert [c for c in result["checks"] if not c["ok"]] == []
    assert result["all_ok"] and result["deleted"]


def test_an_engine_that_dies_fails_the_model_and_the_delete_returns(live_sdk):
    """Catches a dead engine that no one notices: its HTTP server stays up and never answers, so the samples in
    flight, the pass behind them and the delete all hung. Rank 0's engine takes the request router with it. An
    unknown token id, sent past the API to rank 0's own server, ends it."""
    client = live_sdk("nemo_rl", **SERVER).create_lora_training_client(base_model=MODEL, rank=8)
    sampler = client.save_weights_and_get_sampling_client().result()
    log = live_sdk.servers[-1].log_path.read_text()
    url = re.findall(r"rank=0\][^\n]*text generation server on (http://[0-9.]+:[0-9]+)", log)[-1]
    in_flight = [ask(sampler, random_tokens(i, 5), max_tokens=20000, stop=[]) for i in range(4)]
    time.sleep(3)   # they are generating by now
    behind = client.forward([ce_datum([5, 6, 7])], "cross_entropy")
    requests.post(url + "/v1/completions", json={"prompt": [[200000, 5]], "max_tokens": 4}, timeout=60)
    errors = []
    for future in in_flight:
        with pytest.raises(Exception, match="engine has died|returned 500") as failed:
            future.result(timeout=100)
        errors.append(str(failed.value))
    assert any("engine has died" in e for e in errors), errors
    with pytest.raises(Exception, match="engine has died"):
        behind.result(timeout=100)
    unload(live_sdk.servers[-1], client.model_id)
