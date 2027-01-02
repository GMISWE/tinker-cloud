"""NemoRLBackend without a cluster: the drain-before-sleep generation lifecycle (a sample is admitted and counted
under the same lock a training op uses to take the engine; the op waits for admitted samples before sleeping; a refit
resets the prefix cache or fails), create and delete, requests refused before they train, and what answers a sampler
pinned before training."""
import asyncio
import logging
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tinkercloud.training.backends.base import BackendError, SampleRequestError
from tinkercloud.training.backends.common.sampling import generation
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl.backend import NemoRLHandle
from tests.datums import ce_datum
from tests.fakes.nemo_rl_cluster import Cluster, stub_builder

from .step_stand_ins import make_rig, run, step

class FakeGeneration:
    def __init__(self, log):
        self.log = log
        self.invalidate_ok = True
        self.loaded = [True, None]   # what each worker's weight update returned; None: a rank with no engine

    def finish_generation(self):
        self.log.append("sleep")
        return True

    def prepare_for_generation(self, *a, **k):
        self.log.append("wake")
        return True

    def update_weights_via_ipc_zmq(self):
        return self.loaded

    def update_weights_from_collective(self):
        self.log.append("nccl-recv")
        return self.loaded

    def invalidate_kv_cache(self):
        self.log.append("invalidate")
        return self.invalidate_ok


@pytest.fixture(autouse=True)
def no_workers_to_read(monkeypatch):
    """A handover logs what its workers' GPUs hold; these policies have no workers."""
    monkeypatch.setattr(nb, "_held_by_rank", lambda policy: [])


class FakePolicy:
    def __init__(self, log):
        self.log = log

    def prepare_for_training(self):
        self.log.append("prepare")

    def offload_after_refit(self):
        self.log.append("offload")

    def sync_params_before_refit(self):
        self.log.append("sync-params")

    def offload_before_refit(self):
        pass

    def get_free_memory_bytes(self):
        return 1 << 30

    def stream_weights_via_ipc_zmq(self, buffer_size_bytes):
        self.log.append("ipc-send")
        return []

    def broadcast_weights_for_collective(self):
        self.log.append("nccl-send")
        return []


def make_handle(log, **kw):
    return NemoRLHandle(model_id="m", backend_type="nemo_rl",
                        policy=FakePolicy(log), policy_generation=FakeGeneration(log), **kw)


def test_create_model_detects_a_vlm_from_config_json(monkeypatch):
    """A VLM the installed transformers cannot name must still get its image preprocessor."""
    monkeypatch.setattr(nb, "read_raw_hf_config",
                        lambda _: {"architectures": ["LlamaForCausalLM"], "vision_config": {}})
    monkeypatch.setattr(nb, "_init_nemo_rl_components", lambda **_: (None, None, None, None, None, None, 1))

    image_utils = ModuleType("tinkercloud.training.backends.nemo_rl.image_utils")
    image_utils.ImagePreprocessor = lambda hf_path: SimpleNamespace(hf_path=hf_path)
    monkeypatch.setitem(sys.modules, image_utils.__name__, image_utils)
    backend = nb.NemoRLBackend()
    backend._builder = stub_builder()

    async def run():
        handle = await backend.create_model("m", "r", "fake/tiny", 1, optimizer="adamw")
        await backend.close()
        return handle

    assert asyncio.run(run()).image_preprocessor is not None


def test_delete_model_warns_and_releases_the_cluster_when_generation_reports_failure(caplog):
    """A generation shutdown that reports False warns; teardown still releases the cluster."""
    calls = []

    class Policy:
        def shutdown(self):
            calls.append("policy")

    class Generation:
        def shutdown(self):
            return False

    handle = NemoRLHandle(model_id="m", backend_type="nemo_rl", policy=Policy(),
                          policy_generation=Generation(), cluster=Cluster("cluster", calls))
    backend = nb.NemoRLBackend()

    async def run():
        backend._open_scheduler(handle)
        await backend.delete_model(handle)
        await backend.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(run())
    assert calls == ["policy", "cluster"]
    assert "generation shutdown failed" in caplog.text


def test_delete_model_raises_when_generation_shutdown_raises():
    """An unexpected generation shutdown error reaches the caller instead of a warning, after the
    cluster is released."""
    calls = []

    class Policy:
        def shutdown(self):
            calls.append("policy")

    class Generation:
        def shutdown(self):
            raise RuntimeError("worker died")

    handle = NemoRLHandle(model_id="m", backend_type="nemo_rl", policy=Policy(),
                          policy_generation=Generation(), cluster=Cluster("cluster", calls))
    backend = nb.NemoRLBackend()

    async def run():
        backend._open_scheduler(handle)
        with pytest.raises(BackendError, match="worker died"):
            await backend.delete_model(handle)
        await backend.close()

    asyncio.run(run())
    assert calls == ["policy", "cluster"]


@pytest.mark.parametrize("error", [RuntimeError("reference worker died"), KeyError("reference_logprobs")])
def test_a_failed_reference_logprob_batch_is_logged(error, caplog):
    """A failed reference logprob batch is logged; every waiter still gets it as a BackendError. The
    KeyError case keeps the handler from narrowing to one exception type."""
    class Backend:
        async def _run_reference_logprobs(self, handle, prompts):
            raise error

    async def run():
        pending = nb._RefLogprobAccumulator(flush_interval_s=0)
        return await asyncio.wait_for(asyncio.gather(
            pending.submit(Backend(), None, [1]), pending.submit(Backend(), None, [2]),
            return_exceptions=True,
        ), timeout=1)

    with caplog.at_level(logging.ERROR):
        errors = asyncio.run(run())
    assert len(errors) == 2
    assert all(isinstance(e, BackendError) and e.original_error is error for e in errors)
    assert "reference logprob batch failed" in caplog.text


async def _sample_after_a_step(backend, handle, **request):
    """`request` on a sampler pinned at v0, once the live weights are v1."""
    handle.policy.outcomes = [1.0]
    await step(backend, handle)
    return await backend.sample(handle, request_id="r", prompt_tokens=[5, 6, 7], pinned_version=0, **request)


@pytest.fixture
def scored_rig(monkeypatch):
    """make_rig's model, its frozen reference answering every prompt with -2 and its engine with -1."""
    async def score_on_the_reference(handle, prompts):
        return [[None] + [-2.0] * (len(prompt) - 1) for prompt in prompts]

    async def generate(handle, pool, request_id, prompt_tokens, num_samples, sampling_params, prompt_logprobs, **_):
        return {"sequences": [{"tokens": [7] * sampling_params["max_tokens"]}] * num_samples,
                "prompt_logprobs": [None, -1.0, -1.0] if prompt_logprobs else None}

    rig = make_rig(monkeypatch, megatron=False)
    monkeypatch.setattr(rig[0], "_run_reference_logprobs", score_on_the_reference)
    monkeypatch.setattr(generation, "sample_over_http", generate)
    return rig


@pytest.mark.parametrize("num_samples, max_tokens", [(2, 1), (1, 2)])
def test_generation_with_prompt_logprobs_from_the_frozen_reference_is_refused(scored_rig, num_samples, max_tokens):
    """Regression guarded: one empty sequence answered as a success, whatever was asked for. (2, 1) catches a check
    of max_tokens alone, (1, 2) a check of num_samples alone."""
    async def body(backend, handle, log):
        with pytest.raises(SampleRequestError, match=re.escape(
                "served with num_samples=1 and max_tokens=1 only (compute_logprobs), got "
                f"num_samples={num_samples} and max_tokens={max_tokens}")):
            await _sample_after_a_step(backend, handle, num_samples=num_samples,
                                       sampling_params={"max_tokens": max_tokens}, prompt_logprobs=True)

    run(scored_rig, body)


def test_compute_logprobs_of_a_sampler_from_before_training_is_scored_by_the_frozen_reference(scored_rig):
    """Catches a refusal that takes in compute_logprobs, which DPO asks its reference for, and an answer without the
    one sequence the SDK counts."""
    async def body(backend, handle, log):
        result = await _sample_after_a_step(backend, handle, num_samples=1, sampling_params={"max_tokens": 1},
                                            prompt_logprobs=True)
        assert result["prompt_logprobs"] == [None, -2.0, -2.0] and len(result["sequences"]) == 1

    run(scored_rig, body)


def test_a_sampler_from_before_training_generates_without_prompt_logprobs(scored_rig):
    """Catches a refusal of every generation on such a sampler: without prompt logprobs the engine serves it."""
    async def body(backend, handle, log):
        result = await _sample_after_a_step(backend, handle, num_samples=2, sampling_params={"max_tokens": 3})
        assert [s["tokens"] for s in result["sequences"]] == [[7, 7, 7]] * 2

    run(scored_rig, body)


def test_slot_counts_while_the_sample_runs():
    async def run():
        h = make_handle([])
        assert h.in_flight_samples == 0 and h._samples_drained.is_set()
        async with nb._sampling_slot(h):
            assert h.in_flight_samples == 1 and not h._samples_drained.is_set()
        assert h.in_flight_samples == 0 and h._samples_drained.is_set()
    asyncio.run(run())


def test_training_waits_for_admitted_samples_before_sleeping():
    async def run():
        log = []
        h = make_handle(log)
        release = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(h):
                log.append("sample-in")
                await release.wait()
                log.append("sample-out")

        s = asyncio.create_task(sample())
        await asyncio.sleep(0.01)

        async def train():
            await nb._gpus_to_trainer(h, "forward")
            log.append("train")

        t = asyncio.create_task(train())
        await asyncio.sleep(0.05)
        assert not h.admits_samples
        assert "sleep" not in log                      # still waiting on the in-flight sample
        release.set()
        await asyncio.gather(s, t)
        assert log == ["sample-in", "sample-out", "sleep", "prepare", "train"]
    asyncio.run(run())


def test_cancelled_sample_releases_its_slot():
    async def run():
        h = make_handle([])
        started = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(h):
                started.set()
                await asyncio.sleep(3600)

        s = asyncio.create_task(sample())
        await started.wait()
        s.cancel()
        with pytest.raises(asyncio.CancelledError):
            await s
        assert h.in_flight_samples == 0 and h._samples_drained.is_set()
    asyncio.run(run())


def test_refit_resets_the_prefix_cache_or_fails(monkeypatch):
    import ray
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    log = []
    policy, gen = FakePolicy(log), FakeGeneration(log)
    nb._refit_policy_generation(policy, gen, colocated_inference=True)
    assert log[-1] == "invalidate" and log.count("invalidate") == 1
    gen.invalidate_ok = False
    with pytest.raises(RuntimeError, match="drain violated"):
        nb._refit_policy_generation(policy, gen, colocated_inference=True)


@pytest.mark.parametrize("colocated, send", [(True, "ipc-send"), (False, "nccl-send")])
def test_a_refit_gathers_the_stepped_params_before_it_sends_them(monkeypatch, colocated, send):
    """Regression guarded: the Megatron worker's all-gather after a step waits for the next forward; a refit
    before it sent each rank's stale copy of the other ranks' shards, and the engine sampled from a mix."""
    import ray
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    log = []
    nb._refit_policy_generation(FakePolicy(log), FakeGeneration(log), colocated_inference=colocated)
    assert log.count("sync-params") == 1
    assert log.index("sync-params") < log.index(send)


@pytest.mark.parametrize("colocated", [True, False])
def test_a_refit_an_engine_worker_reports_failed_raises(monkeypatch, colocated):
    """Regression guarded: a worker that could not load the weights returns False; the refit dropped the
    answer and the engine served its old weights under the new version."""
    import ray
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    log = []
    policy, gen = FakePolicy(log), FakeGeneration(log)
    gen.loaded = [True, False, None]
    with pytest.raises(RuntimeError, match="failed to load"):
        nb._refit_policy_generation(policy, gen, colocated_inference=colocated)
    assert "invalidate" not in log


def test_split_training_leaves_the_engine_with_its_samples():
    async def run():
        log = []
        h = make_handle(log, colocated_inference=False)
        release = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(h):
                log.append("sample-in")
                await release.wait()
                log.append("sample-out")

        s = asyncio.create_task(sample())
        await asyncio.sleep(0.01)
        await nb._gpus_to_trainer(h, "forward")      # returns at once
        log.append("train")
        assert h.admits_samples and h.in_flight_samples == 1
        release.set()
        await s
        assert log == ["sample-in", "prepare", "train", "sample-out"]
        # delete still drains (no sample may be mid-flight on a torn-down engine)
        await nb._drain_samples(h)
        assert not h.admits_samples and "sleep" not in log
    asyncio.run(run())


def test_version_bumps_after_the_swap(monkeypatch):
    seen = []

    async def fake_refit(handle):
        seen.append(("refit", h.weight_version, h.generation_synced_version))

    monkeypatch.setattr(nb, "_refit", fake_refit)
    h = make_handle([], colocated_inference=False, weight_version=3, generation_synced_version=3)
    asyncio.run(nb._advance_weights(h))
    assert seen == [("refit", 3, 3)]                   # swap runs before the bump
    assert (h.weight_version, h.generation_synced_version) == (4, 4)


def test_deferred_refit_under_staleness_k_bumps_only_the_trainer(monkeypatch):
    async def no_refit(handle):
        pytest.fail("refit must be deferred")

    monkeypatch.setattr(nb, "_refit", no_refit)
    log = []
    h = make_handle(log, colocated_inference=False, staleness_k=1, weight_version=2, generation_synced_version=2)
    asyncio.run(nb._advance_weights(h))
    assert (h.weight_version, h.generation_synced_version) == (3, 2) and "wake" not in log


def test_deferred_refit_colocated_offloads_the_policy_for_the_next_step(monkeypatch):
    """Colocated, the stale wake offloads the trainer like a refit would, so the
    next optim_step must run prepare_for_training again."""
    async def no_refit(handle):
        pytest.fail("refit must be deferred")

    monkeypatch.setattr(nb, "_refit", no_refit)
    log = []
    h = make_handle(log, colocated_inference=True, staleness_k=1, weight_version=2,
                    generation_synced_version=2, gpus=nb.GpuHolder.TRAINER,
                    config={"policy": {"megatron_cfg": {"enabled": False}}})
    asyncio.run(nb._advance_weights(h))
    assert (h.weight_version, h.generation_synced_version) == (3, 2)
    assert h.gpus is nb.GpuHolder.ENGINE and "offload" in log


def test_create_time_split_sync_tolerates_a_busy_prefix_cache(monkeypatch):
    """The Ray-driven NCCL sync is used once, at create_model, before any HTTP
    traffic exists; later refits go over the workers' app (test_nemorl_http_sampling)."""
    import ray
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    log = []
    policy, gen = FakePolicy(log), FakeGeneration(log)
    gen.invalidate_ok = False
    nb._refit_policy_generation(policy, gen, colocated_inference=False)   # no raise: the salt covers it
    assert log == ["sync-params", "nccl-send", "nccl-recv", "invalidate"]
    with pytest.raises(RuntimeError, match="drain violated"):
        nb._refit_policy_generation(policy, gen, colocated_inference=True)


@pytest.mark.parametrize("field", ["target_tokens", "weights"])
def test_invalid_sft_opens_no_step(field):
    """Regression guarded: a batch the converter refuses that opened a step first (the engine asleep and
    the step's loss fixed by a request that trained nothing)."""
    log = []
    backend = nb.NemoRLBackend()
    handle = make_handle(log)
    datum = ce_datum([10, 20, 30], [20, 30, 40], [1.0, 1.0, 1.0])
    datum.loss_fn_inputs[field].values = [1]
    with pytest.raises(BackendError, match=f"datum 1: {field} has 1 entries for 3 tokens"):
        asyncio.run(backend.forward_backward(handle, [ce_datum([1]), datum], "cross_entropy"))
    assert handle.step is None and log == []


def test_learning_rate_rpc_failure_is_a_backend_error():
    from tinkercloud.training.backends.nemo_rl.backend import _set_learning_rate

    class _WorkerGroup:
        def run_all_workers_single_data(self, *a, **k):
            raise RuntimeError("actor died")

    class _Policy:
        worker_group = _WorkerGroup()

    with pytest.raises(BackendError, match=re.escape("could not set learning rate 0.5")):
        _set_learning_rate(_Policy(), 0.5)
