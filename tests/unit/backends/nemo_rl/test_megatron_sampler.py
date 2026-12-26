"""The megatron sampler without a GPU: the settings it refuses, the NeMo RL config it builds, and the
/v1/completions codec against a stand-in of the engine's server."""
import asyncio
import json
import math
import threading

import httpx
import pytest

from tinkercloud.training.backends.base import BackendError, ModelFailed, SampleRequestError
from tinkercloud.training.backends.common.sampling import generation
from tinkercloud.training.backends.common.sampling.megatron_client import MegatronGenerateClient
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl import builder as builder_module
from tinkercloud.training.backends.nemo_rl.config import NemoRLConfig
from tests.datums import ce_datum

from .step_stand_ins import make_rig, run

ON = {"sampler": "megatron", "megatron": True}
PARAMS = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8}
VOCAB = 1000
DENSE = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "max_position_embeddings": 32768}
MOE = {"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "max_position_embeddings": 32768,
       "num_experts": 16}


def policy_config(monkeypatch, hf_config, overrides, **kw):
    monkeypatch.setattr(builder_module, "read_raw_hf_config", lambda base_model: hf_config)
    cfg = NemoRLConfig.from_env(overrides, environ={})
    config, _ = builder_module.NemoRLArgumentBuilder(config=cfg).build_args(base_model="org/model", num_gpus=2, **kw)
    return config["policy"]


# ---------------------------------------------------------------- settings

@pytest.mark.parametrize("change, named", [
    ({"megatron": False}, "megatron=True"),
    ({"colocated": False, "inference_gpus": 1}, "colocated=True"),
    ({"staleness_k": 1}, "staleness_k=0"),
    ({"inference_tp": 1}, "inference_tp unset"),
    ({"megatron_logprob_chunk_size": 1024}, "megatron_logprob_chunk_size unset"),
])
def test_a_setting_the_sampler_cannot_serve_is_refused_by_name_at_startup(change, named):
    """Catches a combination that starts the server and then fails, or samples stale weights, at the first model."""
    NemoRLConfig.from_env(ON, environ={})   # the sampler alone starts
    with pytest.raises(ValueError, match=f"sampler=megatron needs {named}"):
        NemoRLConfig.from_env({**ON, **change}, environ={})


def test_experts_above_tensor_parallel_one_are_refused_at_create(monkeypatch):
    """Catches a create that fails in the workers, minutes later, on an expert layer that takes no LoRA."""
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        policy_config(monkeypatch, MOE, ON, parallelism={"tensor_parallel": 2})


def test_a_vision_language_model_is_refused_at_create(monkeypatch):
    """Catches a multimodal module driven by the text model's inference wrapper, with positions the trainer does
    not use."""
    with pytest.raises(ValueError, match="text models only"):
        policy_config(monkeypatch, {**DENSE, "vision_config": {"depth": 1}}, ON)


def test_expandable_segments_are_refused_at_create(monkeypatch):
    """Catches a create that fails in the workers, with the GPUs taken, on the allocator setting that a Megatron
    trainer without the sampler may run with."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    segments = {"megatron": True, "megatron_alloc_conf": "max_split_size_mb:128,expandable_segments:True"}
    with pytest.raises(ValueError, match="megatron_alloc_conf"):
        policy_config(monkeypatch, DENSE, {**ON, **segments})
    policy_config(monkeypatch, DENSE, segments)
    policy_config(monkeypatch, DENSE, {**ON, **segments, "debug_train_only": True})
    # a worker without its own value gets the server's
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="the server's environment"):
        policy_config(monkeypatch, DENSE, ON)
    policy_config(monkeypatch, DENSE, {**ON, "megatron_alloc_conf": "expandable_segments:False"})


@pytest.mark.parametrize("experts", [{"n_routed_experts": 64}, {"text_config": {"num_experts": 16, "vocab_size": 9}}])
def test_a_model_whose_expert_count_is_not_found_is_refused_at_create(monkeypatch, experts):
    """Catches a model with experts set up as a dense one: it would sample on the training model's dispatcher."""
    with pytest.raises(ValueError, match="declares experts"):
        policy_config(monkeypatch, {**DENSE, **experts}, ON)
    policy_config(monkeypatch, {**DENSE, "num_local_experts": 0, "num_experts_per_tok": 0}, ON)   # dense, and says so


@pytest.mark.parametrize("hf_config, own_copy", [(DENSE, False), (MOE, True)])
def test_the_config_runs_one_set_of_kernels_and_copies_weights_for_experts_only(monkeypatch, hf_config, own_copy):
    """Catches the trainer left on its own kernels, which breaks bit equality, and a model with experts sampled
    on the training model, whose expert dispatcher cannot run in a CUDA graph."""
    policy = policy_config(monkeypatch, hf_config, ON)
    engine = policy["generation"]["mcore_generation_config"]
    assert policy["generation"]["backend"] == "megatron" and "vllm_cfg" not in policy["generation"]
    assert policy["megatron_cfg"]["batch_invariant_mode"] is True
    assert policy["generation"]["refit_transport"] == ("mcore" if own_copy else None)
    assert engine["refit_backend"] == ("nccl" if own_copy else None)
    assert engine["logprobs_mode"] == "processed_logprobs"   # the tempered value, as on vLLM


def test_a_layout_nemo_rl_refuses_fails_before_the_gpus_are_taken(monkeypatch):
    """Catches a create at tensor parallel 4 that starts every worker and then shows a worker's traceback."""
    pytest.importorskip("nemo_rl")
    import nemo_rl.distributed.virtual_cluster as virtual_cluster
    monkeypatch.setattr(virtual_cluster, "RayVirtualCluster", lambda **_: pytest.fail("the GPUs were taken"))
    monkeypatch.setattr(builder_module, "read_raw_hf_config", lambda base_model: DENSE)
    config, _ = builder_module.NemoRLArgumentBuilder(config=NemoRLConfig.from_env(ON, environ={})).build_args(
        base_model="org/model", num_gpus=4, parallelism={"tensor_parallel": 4})
    with pytest.raises(ValueError, match="tensor_model_parallel_size"):
        nb._init_nemo_rl_components(config, None, debug_train_only=False, colocated_inference=True)


def test_the_vllm_config_carries_nothing_of_the_megatron_sampler(monkeypatch):
    """Catches a batch-invariant key written outside the sampler's branch: every vLLM deployment would train on
    the slower kernels."""
    policy = policy_config(monkeypatch, MOE, {"megatron": True})
    assert policy["generation"]["backend"] == "vllm" and policy["generation"]["vllm_kwargs"]["moe_backend"] == "triton"
    assert "mcore_generation_config" not in policy["generation"]
    assert not {"batch_invariant_mode", "attention_backend"} & set(policy["megatron_cfg"])
    assert policy["megatron_cfg"]["moe_router_dtype"] == "fp64"   # the sampler's branch sets fp32


# ---------------------------------------------------------------- refit

def test_a_refit_offloads_the_trainer_before_the_engine_wakes(monkeypatch):
    """Catches the vLLM weight transfer run on this engine, which has no such route, and a wake before the
    offload, when the trainer's optimizer still holds the memory the KV cache needs."""
    log = []
    monkeypatch.setattr(nb, "_dead_engine_ranks", lambda policy: [])

    class Policy:
        def offload_before_refit(self):
            log.append("offload")

    class Engine:
        woke = True

        def prepare_for_generation(self):
            log.append("wake")
            return self.woke

    handle = nb.NemoRLHandle(model_id="m", backend_type="nemo_rl", policy=Policy(), policy_generation=Engine(),
                             sampler="megatron")
    asyncio.run(nb._refit(handle))
    assert log == ["offload", "wake"]
    Engine.woke = False
    with pytest.raises(RuntimeError, match="did not wake"):
        asyncio.run(nb._refit(handle))


@pytest.mark.parametrize("dead, limit, named", [([1], 30, "engine has died"), ([], 0.05, "did not answer within")])
def test_an_engine_that_died_fails_the_model_instead_of_holding_every_later_pass(monkeypatch, dead, limit, named):
    """Catches a sleep sent to an engine that is gone, before the call or during it: an error in Megatron's engine
    ends its thread, not its worker, so the sleep never returned, and the pass, those queued behind it and the
    delete hung (seen on a GPU)."""
    monkeypatch.setattr(nb, "MEGATRON_ENGINE_TIMEOUT_S", limit)
    monkeypatch.setattr(nb, "_dead_engine_ranks", lambda policy: dead)

    async def body(backend, handle, log):
        killed = threading.Event()
        monkeypatch.setattr(handle.policy_generation, "finish_generation", lambda: killed.wait(20))
        monkeypatch.setattr(nb, "_force_release", lambda h: (log.append("released"), killed.set()))
        handle.sampler = "megatron"
        with pytest.raises(ModelFailed, match=named):
            await backend.forward(handle, [ce_datum([1, 2, 3])], "cross_entropy")
        assert "released" in log and handle.torn_down
        await backend.delete_model(handle)

    run(make_rig(monkeypatch, megatron=True), body)


@pytest.mark.parametrize("worker_gone", [False, True])
@pytest.mark.parametrize("pass_behind", [False, True])
def test_an_engine_that_dies_under_samples_fails_them_and_the_model(monkeypatch, worker_gone, pass_behind):
    """Catches a pass that waits for samples no one will answer: the engine's HTTP server outlives the engine. Also
    a dead worker, whose error frees one sample per interval, and a model that only samples and is never failed.
    The samples in flight share one look at the workers per interval."""
    ray = pytest.importorskip("ray")
    monkeypatch.setattr(nb, "MEGATRON_ENGINE_CHECK_S", 0.05)
    looks = []

    def look(policy):
        looks.append(1)
        if len(looks) > 2 and worker_gone:
            raise ray.exceptions.RayActorError()
        return [0] if len(looks) > 2 else []

    monkeypatch.setattr(nb, "_dead_engine_ranks", look)

    async def never(*args, **kw):
        await asyncio.Event().wait()

    monkeypatch.setattr(generation, "sample_over_http", never)

    async def body(backend, handle, log):
        handle.sampler, handle.vocab_size = "megatron", VOCAB
        samples = [asyncio.ensure_future(backend.sample(
            handle, request_id=str(i), prompt_tokens=[5], num_samples=1, sampling_params=PARAMS)) for i in range(20)]
        await asyncio.sleep(0)
        behind = asyncio.ensure_future(backend.forward(handle, [ce_datum([1, 2, 3])], "cross_entropy")) if pass_behind else None
        for error in await asyncio.wait_for(asyncio.gather(*samples, return_exceptions=True), 10):
            assert isinstance(error, BackendError) and "engine has died" in str(error)
        later = behind or backend.sample(handle, request_id="late", prompt_tokens=[5], num_samples=1, sampling_params=PARAMS)
        with pytest.raises(ModelFailed, match="engine has died"):
            await asyncio.wait_for(later, 10)
        assert len(looks) == 3 and handle.in_flight_samples == 0
        assert [call for call in log if call == "policy.kill(force=True)"] == ["policy.kill(force=True)"]
        await asyncio.wait_for(backend.delete_model(handle), 10)

    run(make_rig(monkeypatch, megatron=True), body)


@pytest.mark.parametrize("dead", [[], [1]])
def test_a_sample_that_errors_at_once_fails_the_model_only_when_the_engine_is_dead(monkeypatch, dead):
    """Catches a worker that went with its HTTP server: each sample is refused in milliseconds, before the first
    look at the engine, so the model took samples for ever. A live engine's error stays the sample's own."""
    async def refused(*args, **kw):
        raise BackendError("unreachable", backend="nemo_rl", operation="sample")

    monkeypatch.setattr(generation, "sample_over_http", refused)
    monkeypatch.setattr(nb, "_dead_engine_ranks", lambda policy: dead)

    async def body(backend, handle, log):
        handle.sampler, handle.vocab_size = "megatron", VOCAB
        ask = dict(prompt_tokens=[5], num_samples=1, sampling_params=PARAMS)
        with pytest.raises(BackendError, match="engine has died" if dead else "unreachable"):
            await backend.sample(handle, request_id="1", **ask)
        await asyncio.sleep(0)   # the model's failure takes its place in the queue
        with pytest.raises(ModelFailed if dead else BackendError) as second:
            await asyncio.wait_for(backend.sample(handle, request_id="2", **ask), 10)
        assert isinstance(second.value, ModelFailed) == bool(dead)

    run(make_rig(monkeypatch, megatron=True), body)


# ---------------------------------------------------------------- refused before the engine


@pytest.mark.parametrize("request_kw, named", [
    ({"sampling_params": {**PARAMS, "stop": ["\n"]}}, "stop sequences as token ids"),
    ({"topk_sample_logprobs": 1}, "top-k logprobs"),
    ({"topk_prompt_logprobs": 1}, "top-k logprobs"),
    ({"prompt_tokens": [5, VOCAB]}, "token id 1000, past the model's vocabulary of 1000"),
])
def test_what_the_engine_does_not_serve_is_the_clients_error_and_leaves_the_gpus_with_the_trainer(
        monkeypatch, request_kw, named):
    """Catches a stop string sent on (the engine compares token ids, so the sample would run past it unnoticed), an
    id past the vocabulary (on a GPU it ended the engine and the trainer beside it), and a refusal that comes only
    after the open step was paused for it."""
    async def body(backend, handle, log):
        handle.sampler, handle.vocab_size, handle.gpus = "megatron", VOCAB, nb.GpuHolder.TRAINER
        with pytest.raises(SampleRequestError, match=named):
            await backend.sample(handle, **{"request_id": "r", "prompt_tokens": [5, VOCAB - 1], "num_samples": 1,
                                            "sampling_params": PARAMS, **request_kw})
        assert handle.gpus is nb.GpuHolder.TRAINER and handle.in_flight_samples == 0

    run(make_rig(monkeypatch, megatron=True), body)


# ---------------------------------------------------------------- codec

def choice(index, logprobs=(-0.5, -1.5), prompt_logprobs=()):
    return {"index": index, "finish_reason": "length", "generation_token_ids": [10 + index, 11],
            "generation_log_probs": list(logprobs),
            "logprobs": {"token_logprobs": [*prompt_logprobs, *logprobs]}}


def generate(choices, *, status=200, sent=None, sampling_params=None, num_samples=1, prompt_logprobs=False,
             error="boom"):
    def handler(request):
        if sent is not None:
            sent.append((request.url.path, json.loads(request.read())))
        # Python's json, as the engine's server uses: it writes an infinity as -Infinity
        return httpx.Response(status, text=json.dumps({"choices": choices}) if status == 200 else error)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await MegatronGenerateClient("http://n1:8001/", http, "nemo_rl").generate(
                [5, 6, 7], {**PARAMS, **(sampling_params or {})}, num_samples, prompt_logprobs, "m@1")
    return asyncio.run(run())


def test_n_samples_are_n_prompts_and_rows_come_back_in_order():
    """Catches `n` sent to a server that has none (one sequence would come back), and rows left in arrival order."""
    sent = []
    out = generate([choice(1), choice(0)], sent=sent, num_samples=2,
                   sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 11, "stop_token_ids": [2]})
    (path, body), = sent
    assert path == "/v1/completions" and "n" not in body
    assert body["prompt"] == [[5, 6, 7], [5, 6, 7]]
    assert (body["temperature"], body["top_p"], body["top_k"], body["seed"], body["stop_token_ids"]) == (0.7, 0.9, 40, 11, [2])
    assert [r["tokens"] for r in out["rows"]] == [[10, 11], [11, 11]]
    assert out["rows"][0]["logprobs"] == [-0.5, -1.5] and out["prompt_logprobs"] is None


def test_the_apis_top_k_of_minus_one_is_sent_as_off():
    """Catches -1, the API's 'no top-k', sent as it is: this engine's 'no top-k' is 0."""
    sent = []
    generate([choice(0)], sent=sent, sampling_params={"top_k": -1})
    assert sent[0][1]["top_k"] == 0


def test_a_uint64_seed_is_sent_inside_int64():
    """Catches 2**64 - 1 sent as it is: the engine refuses a seed past int64, and the API takes a uint64."""
    sent = []
    generate([choice(0)], sent=sent, sampling_params={"seed": 2**64 - 1})
    assert 0 <= sent[0][1]["seed"] < 2**63


@pytest.mark.parametrize("stop, ignore_eos", [([], True), (None, False), ([3], False)])
def test_only_an_empty_stop_list_turns_eos_off(stop, ignore_eos):
    """Catches stop=[] ending at EOS, and a default sample that runs past it."""
    sent = []
    generate([choice(0)], sent=sent, sampling_params={"stop": stop})
    assert sent[0][1]["ignore_eos"] is ignore_eos


def test_prompt_logprobs_are_the_echoed_ones_without_the_first():
    """Catches the sampled tokens' logprobs returned as the prompt's, and a floored one left at -9999."""
    out = generate([choice(0, prompt_logprobs=[None, -0.25, -9999.0])], prompt_logprobs=True)
    assert out["prompt_logprobs"] == [None, -0.25, -math.inf]
    with pytest.raises(BackendError, match="did not score all"):
        generate([choice(0, prompt_logprobs=[None, None, -0.25])], prompt_logprobs=True)


def test_a_request_larger_than_the_whole_kv_cache_is_the_clients_error_and_names_the_setting():
    """Catches the engine's 400 passed on as a server fault that names nothing to change."""
    with pytest.raises(SampleRequestError, match="BlockOverflowError.*megatron_kv_cache_gb"):
        generate([], status=400, error="Inference request(s) failed: Request 0: BlockOverflowError")


@pytest.mark.parametrize("floor, named", [(-9999.0, "no probability"), (-math.inf, "not JSON")])
def test_a_sampled_token_of_no_probability_fails_the_request(floor, named):
    """Catches such a token handed to a client that trains on it: a draw never has probability 0, so the logits
    were broken."""
    with pytest.raises(BackendError, match=named):
        generate([choice(0, logprobs=(-0.5, floor))])


@pytest.mark.parametrize("answer, named", [
    (dict(choices=[choice(0)], num_samples=2), "1 of 2 sequences"),
    (dict(choices=[choice(0, logprobs=(-0.5,))]), "2 tokens but 1 logprobs"),
    (dict(choices=[], status=500), "http://n1:8001 returned 500"),
])
def test_a_broken_answer_names_the_server(answer, named):
    """Catches a short or failed answer returned as a sample."""
    with pytest.raises(BackendError, match=named):
        generate(**answer)
